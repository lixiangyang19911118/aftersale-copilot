"""进程内的变更广播：谁改了工单，就通知所有正在看的连接。

为什么需要它，而不是让前端继续每 5 秒拉一次：轮询的问题不是"多几个请求"，
而是**客户端在猜"变了没有"，而服务端明明知道**。这里就是把"知道"这件事接出去。

实现上有三个约束决定了它长这样：

**一、订阅者是 asyncio.Queue，发布者在别的线程。**
`deps.update_ticket` 是在 FastAPI 的线程池里被调用的（同步路由、SSE 生产线程都算），
而消费者在事件循环里。`asyncio.Queue` 不是线程安全的，所以发布必须走
`loop.call_soon_threadsafe` 把投递动作搬回那个循环 —— 这是跨线程操作 asyncio
对象的唯一正确姿势，直接 `put_nowait` 会偶发丢失甚至损坏队列状态。

**二、队列必须限长，满了就丢。**
订阅者如果真的卡住（比如浏览器标签被挂起），无界队列会一直涨，直到进程被打爆。
丢事件的代价极低：队列流的每帧都是**全量快照**，不是增量，丢一帧下一帧就补回来了。
"用全量快照代替增量事件"是这里最省事的一个决定，代价只是每帧稍大。

**三、事件循环已经关掉的订阅者要能自己掉出去。**
`call_soon_threadsafe` 对一个已关闭的循环会抛 RuntimeError。捕获后顺手退订，
否则一次重载就会在内存里留一个永远收不到消息的空壳。
"""

from __future__ import annotations

import asyncio
import contextlib
import threading

_QUEUE_MAX = 8

_subscribers: set[tuple[asyncio.Queue, asyncio.AbstractEventLoop]] = set()
_lock = threading.Lock()


def subscribe() -> asyncio.Queue:
    """在事件循环里调用（也就是在 async 函数里）。返回的队列每次收到一个标记。"""
    queue: asyncio.Queue = asyncio.Queue(maxsize=_QUEUE_MAX)
    with _lock:
        _subscribers.add((queue, asyncio.get_running_loop()))
    return queue


def unsubscribe(queue: asyncio.Queue) -> None:
    with _lock:
        for item in [s for s in _subscribers if s[0] is queue]:
            _subscribers.discard(item)


def publish() -> None:
    """任何线程都可以调。不传内容——订阅者收到信号后自己去取最新快照。"""
    with _lock:
        targets = list(_subscribers)

    for queue, loop in targets:
        try:
            loop.call_soon_threadsafe(_offer, queue)
        except RuntimeError:
            unsubscribe(queue)  # 循环已关闭，这个订阅者已经死了


def _offer(queue: asyncio.Queue) -> None:
    with contextlib.suppress(asyncio.QueueFull):
        queue.put_nowait(True)  # 满了就丢：下一帧是全量快照


def subscriber_count() -> int:
    """给 /health 用。看到它一直是 0，说明前端没连上。"""
    with _lock:
        return len(_subscribers)
