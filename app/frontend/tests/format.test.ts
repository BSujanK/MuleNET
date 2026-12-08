import { expect, test } from "vitest";
import { count, decimal, meanAndStd, metricModelName, percent, timestamp } from "../lib/format";

test("formats amounts and proportions with their displayed units", () => {
  expect(count(192060)).toBe("192,060");
  expect(decimal(192060.2)).toBe("192,060.20");
  expect(percent(0.001)).toBe("0.1%");
  expect(percent(0.725)).toBe("72.5%");
});

test("keeps null deviations absent and retains measured zero deviation", () => {
  expect(meanAndStd(74.3, null)).toBe("74.30");
  expect(meanAndStd(66.1, 0)).toBe("66.10 ± 0.00");
  expect(metricModelName("mega_pna_ens", 4)).toBe("MEGA-PNA ensemble (mean of 4 seeds)");
});

test("formats timestamps in UTC regardless of the browser timezone", () => {
  expect(timestamp(1662809699)).toBe("2022-09-10 11:34:59");
});
