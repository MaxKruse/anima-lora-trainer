import { describe, expect, test } from "bun:test";
import {
  RULE34_ACCOUNT_OPTIONS_URL,
  RULE34_SEARCH_SYNTAX,
  hasRule34Credentials,
} from "./rule34";

describe("rule34 credentials helpers", () => {
  test("requires both api key and user id", () => {
    expect(hasRule34Credentials(null)).toBe(false);
    expect(
      hasRule34Credentials({ rule34_api_key: "abc", rule34_user_id: null }),
    ).toBe(false);
    expect(
      hasRule34Credentials({ rule34_api_key: "  ", rule34_user_id: "1" }),
    ).toBe(false);
    expect(
      hasRule34Credentials({ rule34_api_key: "abc", rule34_user_id: "1" }),
    ).toBe(true);
  });

  test("points at the account options page and documents tag syntax", () => {
    expect(RULE34_ACCOUNT_OPTIONS_URL).toBe(
      "https://rule34.xxx/index.php?page=account&s=options",
    );
    expect(RULE34_SEARCH_SYNTAX.map((item) => item.example)).toContain(
      "1girl+blonde_hair",
    );
  });
});
