import type { Metadata } from "next";
import { EarlyWarning } from "../../components/early-warning";

export const metadata: Metadata = { title: "Early warning" };

export default function Early() {
  return <EarlyWarning />;
}
