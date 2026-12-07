"""HTTP 接口层：把图包成可被工单系统调用的服务。

    python -m aftersale_copilot serve --port 8011

四个接口对应人机协同的完整闭环：

    POST /tickets                     提交工单（可能挂起等审批）
    GET  /tickets/{thread_id}         查单个工单
    GET  /tickets?status=pending      待审批队列
    POST /tickets/{thread_id}/approve 审批并续跑

交互式文档在 /docs。Swagger UI 的静态资源放在 api/static/ 本地托管，
不走 CDN——内网/国内网络访问不到 cdn.jsdelivr.net，页面会渲染成空白。
"""
