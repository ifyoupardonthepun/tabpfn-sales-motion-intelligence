import { bindings, defineConfig } from "cf/config";
import * as entrypoint from "./src/index.ts" with { type: "cf-worker" };

export default defineConfig({
  worker: {
    name: "replace-with-your-worker-name",
    compatibilityDate: "2026-12-17",
    entrypoint,
    env: {
      API_ORIGIN: "https://api.example.com",
      VPC_SERVICE: bindings.vpcService({
        id: "REPLACE_WITH_YOUR_PRIVATE_SERVICE_ID",
        dev: { remote: true },
      }),
    },
  },
});
