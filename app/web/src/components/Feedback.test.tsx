import { describe, expect, mock, test } from "bun:test";
import { fireEvent, render, screen } from "@testing-library/react";
import { EmptyState, ErrorBanner, ErrorBox, LoadingState } from "./Feedback";

describe("Feedback", () => {
  test("LoadingState announces a default status", () => {
    render(<LoadingState />);
    expect(screen.getByRole("status").textContent).toBe("Loading…");
  });

  test("LoadingState announces a contextual label", () => {
    render(<LoadingState label="Checking your system…" />);
    expect(screen.getByRole("status").textContent).toBe("Checking your system…");
  });

  test("ErrorBanner keeps the shared refresh-retry wording", () => {
    render(<ErrorBanner message="network down" />);
    expect(screen.getByRole("status").textContent).toBe(
      "last refresh failed - retrying: network down",
    );
  });

  test("ErrorBox renders the message and invokes Retry and the action", () => {
    const retry = mock(() => {});
    const action = mock(() => {});
    render(
      <ErrorBox
        message="boom"
        onRetry={retry}
        action={{ label: "Back to datasets", onClick: action }}
      />,
    );
    expect(screen.getByText("boom")).toBeTruthy();
    fireEvent.click(screen.getByRole("button", { name: "Retry" }));
    fireEvent.click(screen.getByRole("button", { name: "Back to datasets" }));
    expect(retry).toHaveBeenCalledTimes(1);
    expect(action).toHaveBeenCalledTimes(1);
  });

  test("EmptyState renders children in the shared panel", () => {
    render(<EmptyState>No datasets yet.</EmptyState>);
    const empty = screen.getByText("No datasets yet.");
    expect(empty.className).toContain("panel");
  });
});
