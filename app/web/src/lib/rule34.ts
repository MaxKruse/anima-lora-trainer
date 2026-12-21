export const RULE34_ACCOUNT_OPTIONS_URL =
  "https://rule34.xxx/index.php?page=account&s=options";

export interface Rule34Credentials {
  rule34_api_key?: string | null;
  rule34_user_id?: string | null;
}

/** Whether both rule34 API credentials are configured in settings. */
export function hasRule34Credentials(
  download: Rule34Credentials | null | undefined,
): boolean {
  if (!download) return false;
  return Boolean(
    download.rule34_api_key?.trim() && download.rule34_user_id?.trim(),
  );
}

/** Human steps for getting a personal rule34.xxx API key. */
export const RULE34_KEY_STEPS = [
  "Sign in at rule34.xxx and open Account > Options > API Access Credentials.",
  "Check Generate New Key and click Save.",
  "Copy the api_key and user_id values into the fields and save settings.",
] as const;

export const RULE34_SEARCH_SYNTAX = [
  {
    example: "1girl+blonde_hair",
    text: "Tags joined with + (or spaces) must all match. The tags= prefix is optional.",
  },
  {
    example: "-text",
    text: "Exclude a tag; (cat~dog) matches either alternative; *_hair is a wildcard; user:uploader filters by uploader.",
  },
  {
    example: "tags=foo,tags=bar+baz",
    text: "Commas separate independent searches. A rule34.xxx listing URL also works.",
  },
] as const;
