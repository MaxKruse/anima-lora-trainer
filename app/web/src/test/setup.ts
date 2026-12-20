import { afterEach } from "bun:test";
import { GlobalRegistrator } from "@happy-dom/global-registrator";

// Register browser globals before loading Testing Library: its `screen`
// helper binds to `document` at module evaluation time.
if (!GlobalRegistrator.isRegistered) {
  GlobalRegistrator.register();
}
(globalThis as { IS_REACT_ACT_ENVIRONMENT?: boolean }).IS_REACT_ACT_ENVIRONMENT =
  true;

const { cleanup } = await import("@testing-library/react");

afterEach(() => {
  cleanup();
});
