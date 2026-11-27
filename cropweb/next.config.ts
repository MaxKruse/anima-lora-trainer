import type { NextConfig } from "next";

// standalone output keeps the Docker runtime image to server.js + static
const nextConfig: NextConfig = {
  output: "standalone",
};

export default nextConfig;
