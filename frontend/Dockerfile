# 知识问答系统 - 前端镜像
# 多阶段：node 构建 vite 产物 -> nginx 托管静态资源并反向代理 /api
FROM node:18-alpine AS build

WORKDIR /app
# 先装依赖（独立一层，源码改动时不重装）
COPY package.json package-lock.json ./
# 国内部署：lockfile 中的 npm 官方源替换为 npmmirror 镜像加速
RUN sed -i 's|https://registry.npmjs.org/|https://registry.npmmirror.com/|g' package-lock.json && npm ci

COPY . .
RUN npm run build

FROM nginx:alpine

COPY nginx.conf /etc/nginx/conf.d/default.conf
COPY --from=build /app/dist /usr/share/nginx/html

EXPOSE 80
HEALTHCHECK --interval=15s --timeout=5s --retries=5 \
    CMD wget -qO- http://127.0.0.1/ >/dev/null 2>&1 || exit 1
