"use client";

import { useRouter } from "next/navigation";
import { Status } from "./ui";

export function ServerError({ message }: { message: string }) {
  const router = useRouter();
  return <Status kind="error" retry={() => router.refresh()}>{message}</Status>;
}
