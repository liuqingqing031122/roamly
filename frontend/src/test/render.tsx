import { render } from "@testing-library/react";
import { MemoryRouter, useLocation } from "react-router";

import { App } from "../App";

/** Renders the whole app at `path`; the current path is shown in `data-testid=location`. */
export function renderApp(path: string) {
  return render(
    <MemoryRouter initialEntries={[path]}>
      <App />
      <Location />
    </MemoryRouter>,
  );
}

function Location() {
  return <output data-testid="location">{useLocation().pathname}</output>;
}
