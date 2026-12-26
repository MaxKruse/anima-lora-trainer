import { describe, expect, test } from "bun:test";
import { render, screen } from "@testing-library/react";
import { NumField, SelectField, TextField } from "./fields";

describe("fields", () => {
  test("TextField and NumField associate labels through htmlFor and unique ids", () => {
    render(
      <>
        <TextField label="Dataset folder" value="" onChange={() => {}} />
        <TextField label="Dataset folder" value="second" onChange={() => {}} />
        <NumField label="max files" value="10" onChange={() => {}} />
      </>,
    );
    const textInputs = screen.getAllByLabelText("Dataset folder") as HTMLInputElement[];
    expect(textInputs).toHaveLength(2);
    expect(textInputs[0].id).toBeTruthy();
    expect(textInputs[1].id).toBeTruthy();
    expect(textInputs[0].id).not.toBe(textInputs[1].id);
    for (const input of textInputs) {
      const label = document.querySelector(`label[for="${input.id}"]`);
      expect(label?.textContent).toBe("Dataset folder");
    }
    const numberInput = screen.getByLabelText("max files") as HTMLInputElement;
    expect(numberInput.type).toBe("number");
    expect(
      document.querySelector(`label[for="${numberInput.id}"]`)?.textContent,
    ).toBe("max files");
  });

  test("SelectField associates its label and options", () => {
    render(
      <SelectField
        label="Type"
        value="character"
        options={[
          { value: "character", label: "character" },
          { value: "style", label: "style" },
        ]}
        onChange={() => {}}
      />,
    );
    const select = screen.getByLabelText("Type") as HTMLSelectElement;
    expect(select.tagName).toBe("SELECT");
    expect(select.options).toHaveLength(2);
    expect(select.value).toBe("character");
    expect(document.querySelector(`label[for="${select.id}"]`)?.textContent).toBe(
      "Type",
    );
  });
});
