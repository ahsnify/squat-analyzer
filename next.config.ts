import type { NextConfig } from "next";

const nextConfig: NextConfig = {
  /* config options here */
  cacheComponents: true,
  partialPrefetching: true,
  // The skill YAML is read from disk at request time (fs + process.cwd()),
  // which static file tracing cannot see. Ship it with every server route
  // that loads it so Vercel deployments can find it.
  outputFileTracingIncludes: {
    "/api/**": ["./skills/**/*"],
  },
  turbopack: {
    rules: {
      "*.css": {
        loaders: ["@tailwindcss/turbopack"],
        as: "*.css",
      },
    },
  },
};

export default nextConfig;
