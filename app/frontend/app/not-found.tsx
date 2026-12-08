import Link from "next/link";
import { PageHeader, Status } from "../components/ui";

export default function NotFound() {
  return <><PageHeader title="Page not found" /><Status>No page matches this address. <Link href="/">Return to overview</Link>.</Status></>;
}
