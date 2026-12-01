import { expect, test } from "@playwright/test";

for (const width of [375, 768, 1024, 1440])
  test(`layout and drawings at ${width} pixels`, async ({ page }) => {
    const errors: string[] = [];
    page.on("pageerror", (e) => errors.push(e.message));
    page.on("console", (m) => m.type() === "error" && errors.push(m.text()));
    await page.setViewportSize({ width, height: 800 });
    await page.goto("/");
    await expect(page.locator("#status")).toHaveText(/Converged/);
    await expect(page.locator("#curve-out")).toHaveText(/FCI -/, { timeout: 60000 });
    const over = await page.evaluate(() => document.documentElement.scrollWidth - document.documentElement.clientWidth);
    expect(over).toBeLessThanOrEqual(0);
    for (const id of ["c-mol", "c-conv", "c-dens", "c-ladder", "c-orb", "c-curve", "c-mode", "c-spec"]) {
      const inked = await page.locator(`#${id}`).evaluate((c: HTMLCanvasElement) => {
        const d = c.getContext("2d")!.getImageData(0, 0, c.width, c.height).data;
        let n = 0;
        for (let i = 0; i < d.length; i += 4) if (Math.abs(d[i] - 0xf4) + Math.abs(d[i + 1] - 0xec) + Math.abs(d[i + 2] - 0xd8) > 24) n++;
        return (4 * n) / d.length;
      });
      expect(inked, id).toBeGreaterThan(0.002);
    }
    // No text box is cut off inside its own element.
    const cut = await page.evaluate(() => [...document.querySelectorAll("p, h1, h2, dt, dd, button, label")].filter((e) => e.scrollWidth > e.clientWidth + 1 && e.clientWidth > 0 && getComputedStyle(e).display !== "inline").map((e) => e.textContent));
    expect(cut).toEqual([]);
    expect(errors).toEqual([]);
  });

test("keyboard operation", async ({ page }) => {
  await page.goto("/");
  await expect(page.locator("#status")).toHaveText(/Converged/);
  await page.locator("#orb-next").focus();
  const before = await page.locator("#orb-out").textContent();
  await page.keyboard.press("Enter");
  await expect(page.locator("#orb-out")).not.toHaveText(before ?? "");
  await page.locator("#c-mol").focus();
  const shot = (): Promise<string> => page.locator("#c-mol").evaluate((c: HTMLCanvasElement) => c.toDataURL());
  const a = await shot();
  await page.keyboard.press("ArrowLeft");
  await expect.poll(shot).not.toBe(a);
});

test("normal modes of water", async ({ page }) => {
  await page.goto("/");
  await expect(page.locator("#status")).toHaveText(/Converged/);
  await page.locator("#vibrate").click();
  await expect(page.locator("#mode option")).toHaveCount(3, { timeout: 60000 });
  await expect(page.locator("#mode option").first()).toHaveText(/21[67]\d/);
});
