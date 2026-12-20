import { beforeEach, describe, expect, mock, test } from "bun:test";
import { fireEvent, render, screen, waitFor } from "@testing-library/react";
import userEvent from "@testing-library/user-event";
import { useState } from "react";
import { fakeApi, sampleImage } from "../test/fakeApi";

mock.module("../api", () => ({ api: fakeApi }));

import type { ImageEntry } from "../api";
import Lightbox from "./Lightbox";

const CAPTION = "a, b";

function renderLightbox(
  overrides: {
    canPrev?: boolean;
    canNext?: boolean;
    entry?: ImageEntry;
  } = {},
) {
  const onClose = mock(() => {});
  const onStep = mock((_delta: number) => {});
  const onSaved = mock((_entry: ImageEntry, _caption: string | null) => {});
  const entry = overrides.entry ?? sampleImage();
  const view = render(
    <Lightbox
      name="demo"
      entry={entry}
      canPrev={overrides.canPrev ?? true}
      canNext={overrides.canNext ?? true}
      onClose={onClose}
      onStep={onStep}
      onSaved={onSaved}
    />,
  );
  return { view, entry, onClose, onStep, onSaved };
}

async function loadedCaption(): Promise<HTMLTextAreaElement> {
  const textarea = (await screen.findByLabelText("Caption")) as HTMLTextAreaElement;
  await waitFor(() => expect(textarea.disabled).toBe(false));
  return textarea;
}

beforeEach(() => {
  fakeApi.datasetCaption.mockReset();
  fakeApi.datasetCaption.mockResolvedValue({ caption: CAPTION });
  fakeApi.saveCaption.mockReset();
  fakeApi.saveCaption.mockImplementation(
    async (_name: string, _path: string, caption: string) => ({
      caption: caption.trim() === "" ? null : caption,
    }),
  );
});

describe("Lightbox focus and keyboard", () => {
  test("focuses Close on open and restores focus on unmount", async () => {
    const trigger = document.createElement("button");
    trigger.textContent = "Thumbnail";
    document.body.appendChild(trigger);
    trigger.focus();
    const { view } = renderLightbox();
    expect(document.activeElement).toBe(
      screen.getByRole("button", { name: "Close image viewer" }),
    );
    await loadedCaption();
    view.unmount();
    expect(document.activeElement).toBe(trigger);
    trigger.remove();
  });

  test("traps Tab and Shift+Tab inside the dialog", async () => {
    const user = userEvent.setup();
    renderLightbox();
    const textarea = await loadedCaption();
    await user.type(textarea, " edited");
    const save = screen.getByRole("button", { name: "Save caption" });
    const previous = screen.getByRole("button", { name: "Previous image" });
    save.focus();
    await user.tab();
    expect(document.activeElement).toBe(previous);
    await user.tab({ shift: true });
    expect(document.activeElement).toBe(save);
  });

  test("Escape closes when the caption is clean", async () => {
    const user = userEvent.setup();
    const { onClose } = renderLightbox();
    await loadedCaption();
    await user.keyboard("{Escape}");
    expect(onClose).toHaveBeenCalledTimes(1);
  });

  test("ArrowLeft and ArrowRight step only outside the caption textarea", async () => {
    const { onStep } = renderLightbox();
    const textarea = await loadedCaption();
    fireEvent.keyDown(window, { key: "ArrowRight" });
    expect(onStep).toHaveBeenLastCalledWith(1);
    fireEvent.keyDown(window, { key: "ArrowLeft" });
    expect(onStep).toHaveBeenLastCalledWith(-1);
    fireEvent.keyDown(textarea, { key: "ArrowRight" });
    fireEvent.keyDown(textarea, { key: "ArrowLeft" });
    expect(onStep).toHaveBeenCalledTimes(2);
  });

  test("does not step past the first or last image", async () => {
    const { onStep } = renderLightbox({ canPrev: false, canNext: false });
    await loadedCaption();
    fireEvent.keyDown(window, { key: "ArrowRight" });
    fireEvent.keyDown(window, { key: "ArrowLeft" });
    expect(onStep).not.toHaveBeenCalled();
  });

  test("Ctrl+Enter saves the edited caption", async () => {
    const user = userEvent.setup();
    const { entry, onSaved } = renderLightbox();
    const textarea = await loadedCaption();
    await user.type(textarea, " edited");
    fireEvent.keyDown(textarea, { key: "Enter", ctrlKey: true });
    await waitFor(() =>
      expect(fakeApi.saveCaption).toHaveBeenCalledWith(
        "demo",
        entry.path,
        "a, b edited",
      ),
    );
    await waitFor(() =>
      expect(onSaved).toHaveBeenCalledWith(entry, "a, b edited"),
    );
    expect(screen.getByText("saved")).toBeTruthy();
  });

  test("saving an empty caption sends the delete value", async () => {
    const user = userEvent.setup();
    const { entry, onSaved } = renderLightbox();
    const textarea = await loadedCaption();
    await user.clear(textarea);
    await user.click(screen.getByRole("button", { name: "Save caption" }));
    await waitFor(() =>
      expect(fakeApi.saveCaption).toHaveBeenCalledWith("demo", entry.path, ""),
    );
    await waitFor(() => expect(onSaved).toHaveBeenCalledWith(entry, null));
  });

  test("a failed caption load shows an alert and can be retried", async () => {
    const user = userEvent.setup();
    fakeApi.datasetCaption.mockRejectedValueOnce(new Error("boom"));
    fakeApi.datasetCaption.mockResolvedValueOnce({ caption: "recovered" });
    renderLightbox();
    expect(await screen.findByText("boom")).toBeTruthy();
    await user.click(screen.getByRole("button", { name: "Retry" }));
    expect(await screen.findByDisplayValue("recovered")).toBeTruthy();
  });
});

describe("Lightbox discard confirmation", () => {
  async function dirtyLightbox() {
    const user = userEvent.setup();
    const rendered = renderLightbox();
    const textarea = await loadedCaption();
    await user.type(textarea, " edited");
    return { ...rendered, user, textarea };
  }

  test("Escape on a dirty caption asks first and cancel keeps editing", async () => {
    const { textarea, onClose } = await dirtyLightbox();
    fireEvent.keyDown(textarea, { key: "Escape" });
    const dialog = await screen.findByRole("dialog", {
      name: "Discard unsaved caption changes?",
    });
    expect(dialog.getAttribute("aria-modal")).toBe("true");
    expect(onClose).not.toHaveBeenCalled();
    expect(document.activeElement).toBe(
      screen.getByRole("button", { name: "Cancel" }),
    );

    fireEvent.keyDown(window, { key: "Escape" });
    await waitFor(() =>
      expect(
        screen.queryByRole("dialog", {
          name: "Discard unsaved caption changes?",
        }),
      ).toBeNull(),
    );
    expect(onClose).not.toHaveBeenCalled();
    expect(
      screen.getByRole("dialog", { name: "Image viewer: 0001.jpg" }),
    ).toBeTruthy();
    expect(document.activeElement).toBe(textarea);
  });

  test("confirming the discard closes the viewer", async () => {
    const { user, textarea, onClose } = await dirtyLightbox();
    fireEvent.keyDown(textarea, { key: "Escape" });
    await user.click(
      await screen.findByRole("button", { name: "Discard changes" }),
    );
    expect(onClose).toHaveBeenCalledTimes(1);
  });

  test("restores focus to the opener after confirming the discard", async () => {
    function ClosingHarness({ onClosed }: { onClosed: () => void }) {
      const [open, setOpen] = useState(true);
      if (!open) return null;
      return (
        <Lightbox
          name="demo"
          entry={sampleImage()}
          canPrev
          canNext
          onClose={() => {
            setOpen(false);
            onClosed();
          }}
          onStep={() => {}}
          onSaved={() => {}}
        />
      );
    }
    const trigger = document.createElement("button");
    trigger.textContent = "Thumbnail";
    document.body.appendChild(trigger);
    trigger.focus();
    const user = userEvent.setup();
    const onClosed = mock(() => {});
    render(<ClosingHarness onClosed={onClosed} />);
    const textarea = await loadedCaption();
    await user.type(textarea, " edited");
    fireEvent.keyDown(textarea, { key: "Escape" });
    await user.click(
      await screen.findByRole("button", { name: "Discard changes" }),
    );
    await waitFor(() => expect(onClosed).toHaveBeenCalledTimes(1));
    expect(
      screen.queryByRole("dialog", { name: "Image viewer: 0001.jpg" }),
    ).toBeNull();
    expect(document.activeElement).toBe(trigger);
    trigger.remove();
  });

  test("confirming a dirty step moves to the next image without closing", async () => {
    const { user, onStep, onClose } = await dirtyLightbox();
    screen.getByRole("button", { name: "Close image viewer" }).focus();
    fireEvent.keyDown(window, { key: "ArrowRight" });
    expect(onStep).not.toHaveBeenCalled();
    await user.click(
      await screen.findByRole("button", { name: "Discard changes" }),
    );
    expect(onStep).toHaveBeenCalledWith(1);
    expect(onClose).not.toHaveBeenCalled();
  });

  test("shortcuts stay disabled while the discard dialog is open", async () => {
    const { textarea, onStep, onSaved } = await dirtyLightbox();
    fireEvent.keyDown(textarea, { key: "Escape" });
    await screen.findByRole("dialog", {
      name: "Discard unsaved caption changes?",
    });
    fireEvent.keyDown(window, { key: "ArrowRight" });
    fireEvent.keyDown(textarea, { key: "ArrowLeft" });
    fireEvent.keyDown(window, { key: "Enter", ctrlKey: true });
    expect(onStep).not.toHaveBeenCalled();
    expect(fakeApi.saveCaption).not.toHaveBeenCalled();
    expect(onSaved).not.toHaveBeenCalled();
    // The user-facing copy never uses an em or en dash.
    expect(document.body.textContent ?? "").not.toMatch(/[\u2013\u2014]/);
  });
});
