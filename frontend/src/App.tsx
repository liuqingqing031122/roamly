import { Route, Routes } from "react-router";

import { Layout } from "./components/Layout";
import { ButtonLink, Card } from "./components/ui";
import { InputPage } from "./pages/InputPage";
import { ProgressPage } from "./pages/ProgressPage";

export function App() {
  return (
    <Layout>
      <Routes>
        <Route path="/" element={<InputPage />} />
        <Route path="/runs/:runId" element={<ProgressPage />} />
        <Route path="*" element={<PageNotFound />} />
      </Routes>
    </Layout>
  );
}

function PageNotFound() {
  return (
    <Card className="mx-auto max-w-3xl">
      <h1 className="font-display text-3xl font-semibold tracking-tight">Page not found</h1>
      <p className="mt-3 text-ink-muted">There is nothing at this address.</p>
      <ButtonLink to="/" variant="primary" className="mt-6">
        Check a new guide
      </ButtonLink>
    </Card>
  );
}
