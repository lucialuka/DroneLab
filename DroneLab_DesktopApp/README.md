<div align="center">
<img width="1200" height="475" alt="GHBanner" src="https://ai.google.dev/static/site-assets/images/share-ais-513315318.png" />
</div>

# Run and deploy your AI Studio app

This contains everything you need to run your app locally.

Source version **v1.3.0**.

View your app in AI Studio: https://ai.studio/apps/5ad8c1f5-7302-4c69-91f2-bd1787c7f605

## Run Locally

**Prerequisites:**  Node.js


1. Install dependencies:
   `npm install`
2. Copy [`.env.example`](.env.example) to `.env.local` and set `GEMINI_API_KEY` to your Gemini API key.
3. Run the app:
   `npm run dev`

```mermaid
flowchart LR
  Install[Install dependencies] --> Configure[Configure the API key]
  Configure --> Run[Start the development server]
```
