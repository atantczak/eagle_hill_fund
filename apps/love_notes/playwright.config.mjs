// End-to-end tests against the local stack (dev/server.py: the real Lambda handler,
// moto for S3 and DynamoDB, the production response headers).
//   npm run test:e2e
import { defineConfig, devices } from '@playwright/test';

const PORT = 8797;

export default defineConfig({
  testDir: 'tests/e2e',
  timeout: 90_000,
  expect: { timeout: 10_000 },
  workers: 1,
  reporter: [['list']],
  use: { baseURL: `http://127.0.0.1:${PORT}`, trace: 'retain-on-failure' },
  projects: [
    // iPhone Safari is the primary target for the reader.
    { name: 'iphone-webkit', use: { ...devices['iPhone 14'] } },
    { name: 'android-chromium', use: { ...devices['Pixel 7'] } },
  ],
  webServer: {
    command: `../../.venv311/bin/python dev/server.py --port ${PORT} --quiet`,
    url: `http://127.0.0.1:${PORT}/api/health`,
    reuseExistingServer: false,
    timeout: 30_000,
  },
});
