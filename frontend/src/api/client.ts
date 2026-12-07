// A small fetch wrapper for the Roamly API.
//
// Every failure becomes an `ApiError` with a `kind`, so pages can choose a friendly
// message without showing raw server or exception text. Nothing is logged here:
// request bodies hold the user's guide, and responses may hold run details.

import type { ErrorBody } from "./types";

export type ApiErrorKind =
  /** The server answered with a non-2xx status. */
  | "http"
  /** The request never got an answer (server down, proxy error, offline). */
  | "network"
  /** A 2xx answer that is not JSON or not the expected shape. */
  | "invalid_response"
  /** The request was cancelled by the page. */
  | "aborted";

export class ApiError extends Error {
  readonly kind: ApiErrorKind;
  readonly status: number | null;
  /** The backend's error code (e.g. "run_not_found"), when it sent one. */
  readonly code: string | null;

  constructor(kind: ApiErrorKind, status: number | null = null, code: string | null = null) {
    // The message is for debugging only and never includes server-provided text.
    super(code ? `${kind} ${status ?? ""} ${code}`.trim() : `${kind} ${status ?? ""}`.trim());
    this.name = "ApiError";
    this.kind = kind;
    this.status = status;
    this.code = code;
  }
}

export function isAbort(error: unknown): boolean {
  return error instanceof ApiError && error.kind === "aborted";
}

/** Checks the shape of a response body and returns it typed, or throws. */
export type Parser<T> = (data: unknown) => T;

interface RequestOptions<T> {
  method?: "GET" | "POST" | "PUT";
  body?: unknown;
  signal?: AbortSignal;
  parse: Parser<T>;
}

export async function request<T>(path: string, options: RequestOptions<T>): Promise<T> {
  const { method = "GET", body, signal, parse } = options;
  const headers: Record<string, string> = { Accept: "application/json" };
  if (body !== undefined) headers["Content-Type"] = "application/json";

  let response: Response;
  try {
    response = await fetch(path, {
      method,
      headers,
      body: body === undefined ? undefined : JSON.stringify(body),
      signal,
      credentials: "same-origin",
    });
  } catch (error) {
    if (signal?.aborted || (error instanceof DOMException && error.name === "AbortError")) {
      throw new ApiError("aborted");
    }
    throw new ApiError("network");
  }

  let data: unknown;
  try {
    data = await response.json();
  } catch {
    if (signal?.aborted) throw new ApiError("aborted");
    if (!response.ok) {
      throw new ApiError(unreachable(response.status) ? "network" : "http", response.status);
    }
    throw new ApiError("invalid_response", response.status);
  }

  if (!response.ok) {
    const error = errorBody(data);
    if (error === null && unreachable(response.status)) {
      throw new ApiError("network", response.status);
    }
    throw new ApiError("http", response.status, error?.code ?? null);
  }

  try {
    return parse(data);
  } catch {
    throw new ApiError("invalid_response", response.status);
  }
}

/**
 * A 5xx answer without the backend's JSON error body did not come from the API: the
 * Vite proxy answers an empty 500 when the backend is not running.
 */
function unreachable(status: number): boolean {
  return status >= 500;
}

function errorBody(data: unknown): ErrorBody | null {
  if (!isObject(data) || !isObject(data.error)) return null;
  const { code, message } = data.error;
  return typeof code === "string" && typeof message === "string" ? { code, message } : null;
}

// --- Shape checks -----------------------------------------------------------------

export function isObject(value: unknown): value is Record<string, unknown> {
  return typeof value === "object" && value !== null && !Array.isArray(value);
}

export class ShapeError extends Error {}

export function expectObject(value: unknown, what: string): Record<string, unknown> {
  if (!isObject(value)) throw new ShapeError(`${what} is not an object`);
  return value;
}

export function expectString(value: unknown, what: string): string {
  if (typeof value !== "string") throw new ShapeError(`${what} is not a string`);
  return value;
}

export function expectNullableString(value: unknown, what: string): string | null {
  return value === null ? null : expectString(value, what);
}

export function expectNumber(value: unknown, what: string): number {
  if (typeof value !== "number" || !Number.isFinite(value)) {
    throw new ShapeError(`${what} is not a number`);
  }
  return value;
}

export function expectOneOf<T extends string>(value: unknown, options: readonly T[], what: string): T {
  if (typeof value !== "string" || !(options as readonly string[]).includes(value)) {
    throw new ShapeError(`${what} has an unexpected value`);
  }
  return value as T;
}
