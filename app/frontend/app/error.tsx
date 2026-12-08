"use client";

import { PageHeader, Status } from "../components/ui";

export default function ErrorPage({ reset }: { reset: () => void }) {
  return <><PageHeader title="Page unavailable" /><Status kind="error" retry={reset}>The page could not be loaded.</Status></>;
}
