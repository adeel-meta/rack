/** @type {import('next').NextConfig} */
const nextConfig = {
  reactStrictMode: true,
  webpack: (config, { dev }) => {
    if (dev) {
      config.plugins.push({
        apply(compiler) {
          // Next.js reverts config.devtool to eval-source-map; apply after that.
          compiler.hooks.afterEnvironment.tap("DisableEvalSourceMap", () => {
            compiler.options.devtool = "cheap-module-source-map";
          });
        },
      });
    }
    return config;
  },
  async rewrites() {
    const backendUrl = process.env.NEXT_PUBLIC_API_URL || "http://localhost:8000";
    return [
      {
        source: "/api/:path*",
        destination: `${backendUrl}/api/:path*`,
      },
      {
        source: "/media/:path*",
        destination: `${backendUrl}/media/:path*`,
      },
    ];
  },
};

export default nextConfig;
