// Client-side checks matching the backend's CreateRunRequest validation, so most
// mistakes are caught before anything is sent.

import { MAX_DESTINATION_CHARS, MAX_GUIDE_CHARS } from "../api/types";

// Control characters the backend refuses (tabs and line breaks are allowed in guides).
// eslint-disable-next-line no-control-regex -- matching control characters is the point
const GUIDE_CONTROL = /[\u0000-\u0008\u000b-\u001f\u007f]/;
// eslint-disable-next-line no-control-regex -- as above
const LINE_CONTROL = /[\u0000-\u001f\u007f]/;

/** Length as the backend counts it: Unicode code points, with CRLF read as LF. */
export function countChars(text: string): number {
  return Array.from(text.replace(/\r\n?/g, "\n")).length;
}

export interface FormErrors {
  destination?: string;
  guide?: string;
}

export function validateRun(destination: string, guide: string): FormErrors {
  const errors: FormErrors = {};

  const place = destination.trim();
  if (!place) {
    errors.destination = "Enter a destination, for example Porto, Portugal.";
  } else if (countChars(place) > MAX_DESTINATION_CHARS) {
    errors.destination = `Keep the destination to ${MAX_DESTINATION_CHARS} characters or fewer.`;
  } else if (LINE_CONTROL.test(place)) {
    errors.destination = "Enter the destination as a single line of plain text.";
  }

  const length = countChars(guide);
  if (!guide.trim()) {
    errors.guide = "Paste the travel guide you'd like to check.";
  } else if (length > MAX_GUIDE_CHARS) {
    errors.guide =
      `Your guide is ${length.toLocaleString("en")} characters long. ` +
      `Shorten it to ${MAX_GUIDE_CHARS.toLocaleString("en")} characters or fewer.`;
  } else if (GUIDE_CONTROL.test(guide.replace(/\r/g, ""))) {
    errors.guide = "Your guide contains hidden control characters. Remove them and try again.";
  }

  return errors;
}
