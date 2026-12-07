// Friendly messages for API errors. Server messages are never shown as they are: the
// UI picks its own text from the error kind, status, and code.

import { ApiError } from "../api/client";

export const NETWORK_MESSAGE =
  "We couldn't reach Roamly. Check that the Roamly server is running, then try again.";
const UNEXPECTED_MESSAGE = "Something went wrong on our side. Please try again in a moment.";
const INVALID_RESPONSE_MESSAGE = "Roamly sent a response we didn't understand. Please try again.";

/** A message for an error while creating a run. */
export function createRunErrorMessage(error: unknown): string {
  if (!(error instanceof ApiError)) return UNEXPECTED_MESSAGE;
  switch (error.kind) {
    case "network":
      return NETWORK_MESSAGE;
    case "invalid_response":
      return INVALID_RESPONSE_MESSAGE;
    case "aborted":
      return "The request was cancelled. Please try again.";
    case "http":
      break;
  }
  switch (error.code) {
    case "not_configured":
      return "The Roamly server isn't fully set up yet, so it can't analyse guides. Check its configuration, then try again.";
    case "invalid_request":
      return "Some details weren't accepted. Check the destination and the guide, then try again.";
    case "request_too_large":
      return "This guide is too large to send. Try a shorter excerpt.";
    case "invalid_host":
      return "The Roamly server only accepts local requests. Open Roamly at http://127.0.0.1:5173 and try again.";
  }
  return UNEXPECTED_MESSAGE;
}

/** A message for an error while loading a run's status (except "not found"). */
export function loadRunErrorMessage(error: unknown): string {
  if (error instanceof ApiError) {
    if (error.kind === "network") return NETWORK_MESSAGE;
    if (error.kind === "invalid_response") return INVALID_RESPONSE_MESSAGE;
    if (error.code === "run_corrupt") {
      return "This run's saved files can't be read, so its progress can't be shown.";
    }
  }
  return UNEXPECTED_MESSAGE;
}

/** A message for an error while retrying a run. */
export function retryErrorMessage(error: unknown): string {
  if (error instanceof ApiError) {
    if (error.kind === "network") return NETWORK_MESSAGE;
    if (error.code === "run_busy") return "This run is still busy. Please wait a moment and try again.";
    if (error.code === "not_configured") {
      return "The Roamly server isn't fully set up yet. Check its configuration, then try again.";
    }
  }
  return "We couldn't restart this run. Please try again in a moment.";
}

const NOT_CONFIGURED_MESSAGE =
  "The Roamly server isn't fully set up yet. Check its configuration, then try again.";

/** A message for an error while loading a run's places. */
export function placesErrorMessage(error: unknown): string {
  if (error instanceof ApiError) {
    if (error.kind === "network") return NETWORK_MESSAGE;
    if (error.kind === "invalid_response") return INVALID_RESPONSE_MESSAGE;
  }
  return "We couldn't load the places of this run. Please try again.";
}

/** A message for an error while searching another name for a place. */
export function searchErrorMessage(error: unknown): string {
  if (error instanceof ApiError) {
    if (error.kind === "network") return NETWORK_MESSAGE;
    if (error.kind === "invalid_response") return INVALID_RESPONSE_MESSAGE;
    switch (error.code) {
      case "search_limit":
        return "This run has used all of its searches. Choose one of the places found so far, or skip this place.";
      case "search_failed":
        return "The place search didn't work this time. Please try again in a moment.";
      case "not_configured":
        return "Place search isn't set up on the Roamly server. Check its configuration, then try again.";
      case "invalid_request":
        return "Enter a name of up to 200 characters, on a single line.";
    }
  }
  return "We couldn't search for this name. Please try again.";
}

/** A message for an error while sending the place decisions. */
export function confirmErrorMessage(error: unknown): string {
  if (error instanceof ApiError) {
    if (error.kind === "network") return NETWORK_MESSAGE;
    if (error.kind === "invalid_response") return INVALID_RESPONSE_MESSAGE;
    switch (error.code) {
      case "incomplete_confirmation":
        return "Choose a match or skip for every place, then confirm again.";
      case "unknown_candidate":
      case "unknown_search":
      case "unknown_place":
      case "place_already_resolved":
      case "duplicate_decision":
      case "invalid_confirmation":
      case "invalid_request":
        return "Some choices weren't accepted. Reload the places, check your choices, and confirm again.";
      case "run_busy":
        return "This run is busy. Please wait a moment and try again.";
    }
  }
  return "We couldn't save your choices. Please try again.";
}

/** A message for an error while starting verification. */
export function verifyErrorMessage(error: unknown): string {
  if (error instanceof ApiError) {
    if (error.kind === "network") return NETWORK_MESSAGE;
    if (error.code === "run_busy") return "This run is still busy. Please wait a moment and try again.";
    if (error.code === "not_configured") return NOT_CONFIGURED_MESSAGE;
  }
  return "We couldn't start verification. Please try again in a moment.";
}

/** A message for an error while loading the results of a completed run. */
export function resultsErrorMessage(error: unknown): string {
  if (error instanceof ApiError) {
    if (error.kind === "network") return NETWORK_MESSAGE;
    if (error.kind === "invalid_response") return INVALID_RESPONSE_MESSAGE;
    if (error.code === "run_corrupt") {
      return "This run's saved results can't be read, so they can't be shown.";
    }
  }
  return "We couldn't load the results of this run. Please try again.";
}

/** A short message when translations can't be loaded (the originals stay visible). */
export function translationErrorMessage(error: unknown): string {
  if (error instanceof ApiError) {
    if (error.kind === "network") return "Translation unavailable: we couldn't reach Roamly.";
    if (error.code === "not_configured") return "Translation isn't set up on the Roamly server.";
  }
  return "Translation unavailable right now.";
}

export function isNotFound(error: unknown): boolean {
  return error instanceof ApiError && error.kind === "http" && error.status === 404;
}
