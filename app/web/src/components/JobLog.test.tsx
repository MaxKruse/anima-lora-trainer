import { describe, expect, mock, test } from "bun:test";
import { fireEvent, render, screen } from "@testing-library/react";
import JobLog from "./JobLog";

function renderLog(
  props: Partial<React.ComponentProps<typeof JobLog>> = {},
) {
  return render(
    <JobLog
      logs={[]}
      streamClosed={false}
      disconnected={false}
      copied={false}
      onCopy={() => {}}
      {...props}
    />,
  );
}

describe("JobLog", () => {
  test("shows the newest line at the top", () => {
    renderLog({ logs: ["first", "second", "third"] });

    expect(screen.getByLabelText("Job log, newest first").textContent).toBe(
      "third\nsecond\nfirst",
    );
  });

  test("stops following when scrolled down and jumps back to the newest", () => {
    renderLog({ logs: ["first", "second"] });
    const log = screen.getByLabelText("Job log, newest first");
    expect(
      screen.queryByRole("button", { name: "Jump to newest" }),
    ).toBeNull();

    log.scrollTop = 80;
    fireEvent.scroll(log);
    const jump = screen.getByRole("button", { name: "Jump to newest" });
    fireEvent.click(jump);

    expect(log.scrollTop).toBe(0);
    expect(
      screen.queryByRole("button", { name: "Jump to newest" }),
    ).toBeNull();
  });

  test("copy reports the copied state", () => {
    const onCopy = mock(() => {});
    const { rerender } = renderLog({
      logs: ["line"],
      onCopy,
    });
    fireEvent.click(screen.getByRole("button", { name: "Copy log" }));
    expect(onCopy).toHaveBeenCalledTimes(1);

    rerender(
      <JobLog
        logs={["line"]}
        streamClosed={false}
        disconnected={false}
        copied
        onCopy={onCopy}
      />,
    );
    expect(screen.getByRole("button", { name: "Copied" })).toBeTruthy();
  });

  test("shows the replaying, empty and disconnect states", () => {
    const { rerender } = renderLog();
    expect(screen.getByText("(replaying output…)")).toBeTruthy();

    rerender(
      <JobLog
        logs={[]}
        streamClosed
        disconnected
        copied={false}
        onCopy={() => {}}
      />,
    );
    expect(screen.getByText("(no output)")).toBeTruthy();
    expect(
      screen.getByText("live stream disconnected - refreshing from poll"),
    ).toBeTruthy();
  });
});
