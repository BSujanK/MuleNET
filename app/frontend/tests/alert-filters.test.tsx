import { act, cleanup, fireEvent, render, screen } from "@testing-library/react";
import userEvent from "@testing-library/user-event";
import { afterEach, expect, test, vi } from "vitest";
import { AlertFilters } from "../components/alert-filters";

afterEach(() => {
  cleanup();
  vi.useRealTimers();
});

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

test("applies dropdown changes immediately and preserves label zero", async () => {
  const user = userEvent.setup();
  const apply = vi.fn();
  render(<AlertFilters {...data} onApply={apply} />);
  await user.selectOptions(screen.getByLabelText("Model"), "multi_pna_eu");
  expect(apply).toHaveBeenLastCalledWith({ model: "multi_pna_eu", flagged: "threshold", sort: "prob" });
  await user.selectOptions(screen.getByLabelText("Flag rule"), "b01");
  await user.selectOptions(screen.getByLabelText("Payment format"), "Wire");
  await user.selectOptions(screen.getByLabelText("Label"), "0");
  await user.selectOptions(screen.getByLabelText("Sort by"), "ts");
  expect(apply).toHaveBeenLastCalledWith({
    model: "multi_pna_eu", flagged: "b01", pay_format: "Wire", label: "0", sort: "ts",
  });
});

test("applies the final valid probability after typing and removes it when cleared", () => {
  vi.useFakeTimers();
  const apply = vi.fn();
  render(<AlertFilters {...data} onApply={apply} />);
  const probability = screen.getByLabelText("Minimum probability (%)");
  fireEvent.change(probability, { target: { value: "7" } });
  fireEvent.change(probability, { target: { value: "72.5" } });
  expect(apply).not.toHaveBeenCalled();
  act(() => { vi.advanceTimersByTime(500); });
  expect(apply).toHaveBeenCalledExactlyOnceWith({ model: "mega_pna_ens", flagged: "threshold", min_prob: "0.725", sort: "prob" });

  fireEvent.change(probability, { target: { value: "101" } });
  act(() => { vi.advanceTimersByTime(500); });
  expect(apply).toHaveBeenCalledOnce();

  fireEvent.change(probability, { target: { value: "" } });
  act(() => { vi.advanceTimersByTime(500); });
  expect(apply).toHaveBeenLastCalledWith({ model: "mega_pna_ens", flagged: "threshold", sort: "prob" });
});
