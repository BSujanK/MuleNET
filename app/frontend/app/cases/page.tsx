import type { Metadata } from "next";
import { CaseQueue } from "../../components/case-queue";

export const metadata: Metadata = { title: "Cases" };

export default function Cases() {
  return <CaseQueue />;
}
