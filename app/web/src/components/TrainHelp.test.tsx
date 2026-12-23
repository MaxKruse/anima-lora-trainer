import { describe, expect, test } from "bun:test";
import { render } from "@testing-library/react";
import TrainHelp from "./TrainHelp";

describe("TrainHelp", () => {
  test("renders an open info box with the training guidance", () => {
    const { container } = render(<TrainHelp />);
    const details = container.querySelector("details");
    expect(details).not.toBeNull();
    expect(details!.hasAttribute("open")).toBe(true);
    expect(details!.className).toContain("notice-info");

    const text = details!.textContent ?? "";
    for (const snippet of [
      "Start with AdamW or Automagic3, then finish with Automagic5",
      "0.000075 x batch size",
      "cosine is the safest scheduler",
      "end-of-run annealing helps bring out detail",
      "adapts the learning rate itself",
      "scheduler choice (cosine or constant) does not matter",
      "finishing pass only",
      "wash out colors",
      "at least 80% of the total steps",
      "0.0003 becomes 0.00045",
      "1.5x",
      "no more than 2000 steps at batch size 1",
      "no less than 600 steps at batch size 8 or higher",
      "never below 0.00001 and never above 0.001",
      "15-25 images",
      "1 or 2 (prefer 1)",
      "25-50 images",
      "2 or 3 (prefer 2)",
      "50-200 images",
      "3 or 4 (prefer 4)",
      "200-600 images",
      "6 or 8 (prefer 8)",
      "600+ images",
      "8 or 16 (either works)",
      "stages train the same LoRA in sequence",
      "weights always carry over",
      "Optimizer state carries over when the optimizer type stays the same",
      "out/<Name>.safetensors",
      "out/<Name>_stageN.safetensors",
      "The final stage file is the finished LoRA",
    ]) {
      expect(text).toContain(snippet);
    }
  });
});
