import { describe, expect, test } from "bun:test";
import { validationFolderLabel } from "./validation";

describe("validationFolderLabel", () => {
  test("labels root subsets without duplicating img", () => {
    expect(validationFolderLabel("")).toBe("img/");
    expect(validationFolderLabel(".")).toBe("img/");
    expect(validationFolderLabel("img")).toBe("img/");
    expect(validationFolderLabel("img/")).toBe("img/");
  });

  test("labels nested subsets relative to the dataset root", () => {
    expect(validationFolderLabel("characters")).toBe("img/characters/");
    expect(validationFolderLabel("img/characters")).toBe("img/characters/");
  });
});
