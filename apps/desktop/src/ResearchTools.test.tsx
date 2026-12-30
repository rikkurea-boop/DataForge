import { cleanup, fireEvent, render, screen, waitFor } from "@testing-library/react";
import { afterEach, expect, it, vi } from "vitest";
import { LanguageProvider } from "./i18n";
import { ResearchTools } from "./ResearchTools";
import { desktopIpc } from "./desktopIpc";

afterEach(cleanup);
it("scopes tools to the project and resets consent after editing", async () => {
  const call = vi.spyOn(desktopIpc, "researchMap").mockResolvedValueOnce({
    operations: { "paper-list": {} }, requires_review: { "source-add": { proposal_id: "required" } },
    models: { candidates: "required" },
  }).mockResolvedValue({ok:true});
  render(<LanguageProvider><ResearchTools project="p" /></LanguageProvider>);
  fireEvent.click(screen.getByText("Advanced research tools"));
  fireEvent.change(await screen.findByRole("combobox"), { target: {value:"source-add"} });
  const submit = screen.getByRole("button", {name:"Run operation"});
  expect(submit).toBeDisabled();
  fireEvent.click(screen.getByRole("checkbox"));
  fireEvent.change(screen.getByRole("textbox"), {target:{value:'{"proposal_id":"ab"}'}});
  expect(submit).toBeDisabled();
  fireEvent.click(screen.getByRole("checkbox"));
  fireEvent.click(submit);
  await waitFor(() => expect(call).toHaveBeenLastCalledWith("p", {
    action:"research_review", payload:{operation:"source-add", inputs:{proposal_id:"ab"}},
  }));
});

it("keeps unpaired scores out of the comparison summary and shows budget skips", async () => {
  vi.spyOn(desktopIpc, "researchMap").mockResolvedValueOnce({
    operations: { "paper-list": {}, "batch-compare": {} }, requires_review: {}, models: {},
  }).mockResolvedValueOnce({
    arms: [
      {bundle_id:"A", status:"completed", paired_measurement:false, score:0.99},
      {bundle_id:"B", status:"halted_budget", paired_measurement:false, score:null},
    ],
    verification_scope:{verdict:"UNVERIFIED"},
  });
  render(<LanguageProvider><ResearchTools project="p" /></LanguageProvider>);
  fireEvent.click(screen.getByText("Advanced research tools"));
  fireEvent.change(await screen.findByRole("combobox"), {target:{value:"batch-compare"}});
  fireEvent.click(screen.getByRole("button", {name:"Run operation"}));
  expect(await screen.findByText("UNVERIFIED / A · unpaired / B · halted_budget")).toBeVisible();
});
