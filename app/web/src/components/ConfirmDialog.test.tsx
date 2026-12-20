import { describe, expect, mock, test } from "bun:test";
import { fireEvent, render, screen } from "@testing-library/react";
import userEvent from "@testing-library/user-event";
import ConfirmDialog from "./ConfirmDialog";

function renderDialog(
  overrides: {
    confirmLabel?: string;
    confirmDisabled?: boolean;
    onConfirm?: () => void;
    onCancel?: () => void;
  } = {},
) {
  const onConfirm = overrides.onConfirm ?? mock(() => {});
  const onCancel = overrides.onCancel ?? mock(() => {});
  const view = render(
    <ConfirmDialog
      title="Delete dataset?"
      confirmLabel={overrides.confirmLabel ?? "Delete"}
      confirmDisabled={overrides.confirmDisabled}
      onConfirm={onConfirm}
      onCancel={onCancel}
    >
      <p>This removes 3 files.</p>
    </ConfirmDialog>,
  );
  return { onConfirm, onCancel, view };
}

describe("ConfirmDialog", () => {
  test("is a labelled modal dialog and focuses Cancel first", () => {
    renderDialog();
    const dialog = screen.getByRole("dialog", { name: "Delete dataset?" });
    expect(dialog.getAttribute("aria-modal")).toBe("true");
    const cancel = screen.getByRole("button", { name: "Cancel" });
    const confirm = screen.getByRole("button", { name: "Delete" });
    expect(document.activeElement).toBe(cancel);
    expect(document.activeElement).not.toBe(confirm);
  });

  test("keeps Tab and Shift+Tab inside the dialog", async () => {
    const user = userEvent.setup();
    renderDialog();
    const cancel = screen.getByRole("button", { name: "Cancel" });
    const confirm = screen.getByRole("button", { name: "Delete" });

    await user.tab();
    expect(document.activeElement).toBe(confirm);
    await user.tab();
    expect(document.activeElement).toBe(cancel);
    await user.tab({ shift: true });
    expect(document.activeElement).toBe(confirm);
    await user.tab({ shift: true });
    expect(document.activeElement).toBe(cancel);
  });

  test("Escape cancels", () => {
    const { onCancel, onConfirm } = renderDialog();
    fireEvent.keyDown(window, { key: "Escape" });
    expect(onCancel).toHaveBeenCalledTimes(1);
    expect(onConfirm).not.toHaveBeenCalled();
  });

  test("a backdrop click cancels but a click inside does not", () => {
    const { onCancel } = renderDialog();
    const dialog = screen.getByRole("dialog");
    fireEvent.click(screen.getByText("This removes 3 files."));
    expect(onCancel).not.toHaveBeenCalled();
    fireEvent.click(dialog.parentElement as HTMLElement);
    expect(onCancel).toHaveBeenCalledTimes(1);
  });

  test("Confirm calls onConfirm", () => {
    const { onConfirm } = renderDialog();
    fireEvent.click(screen.getByRole("button", { name: "Delete" }));
    expect(onConfirm).toHaveBeenCalledTimes(1);
  });

  test("confirmDisabled prevents confirmation", () => {
    const { onConfirm } = renderDialog({ confirmDisabled: true });
    const confirm = screen.getByRole("button", { name: "Delete" });
    expect((confirm as HTMLButtonElement).disabled).toBe(true);
    fireEvent.click(confirm);
    expect(onConfirm).not.toHaveBeenCalled();
  });

  test("restores focus to the previously focused element on unmount", () => {
    const trigger = document.createElement("button");
    trigger.textContent = "Open";
    document.body.appendChild(trigger);
    trigger.focus();
    const { view } = renderDialog();
    expect(document.activeElement).toBe(screen.getByRole("button", { name: "Cancel" }));
    view.unmount();
    expect(document.activeElement).toBe(trigger);
    trigger.remove();
  });
});
