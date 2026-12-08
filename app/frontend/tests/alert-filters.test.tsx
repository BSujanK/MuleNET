import { cleanup, render, screen } from "@testing-library/react";
import userEvent from "@testing-library/user-event";
import { afterEach, expect, test, vi } from "vitest";
import { AlertFilters } from "../components/alert-filters";

afterEach(cleanup);

const data = {
  models: ["multi_pna_eu", "mega_pna_ens"],
  defaultModel: "mega_pna_ens",
  formats: ["ACH", "Wire"],
};

test("uses the data's default model and omits unset optional filters", async () => {
  const apply = vi.fn();
  render(<AlertFilters {...data} onApply={apply} />);
  await userEvent.click(screen.getByRole("button", { name: "Apply filters" }));
  expect(apply).toHaveBeenCalledWith({ model: "mega_pna_ens", flagged: "threshold", sort: "prob" });
});

test("converts the probability percentage and preserves label zero", async () => {
  const user = userEvent.setup();
  const apply = vi.fn();
  render(<AlertFilters {...data} onApply={apply} />);
  await user.selectOptions(screen.getByLabelText("Model"), "multi_pna_eu");
  await user.selectOptions(screen.getByLabelText("Flag rule"), "b01");
  await user.type(screen.getByLabelText("Minimum probability (%)"), "72.5");
  await user.selectOptions(screen.getByLabelText("Payment format"), "Wire");
  await user.selectOptions(screen.getByLabelText("Label"), "0");
  await user.selectOptions(screen.getByLabelText("Sort by"), "ts");
  await user.click(screen.getByRole("button", { name: "Apply filters" }));
  expect(apply).toHaveBeenCalledOnce();
  expect(apply).toHaveBeenCalledWith({
    model: "multi_pna_eu", flagged: "b01", min_prob: "0.725", pay_format: "Wire", label: "0", sort: "ts",
  });
});
