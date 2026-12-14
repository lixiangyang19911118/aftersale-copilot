/* ==========================================================================
   售后工单 Copilot · 前端逻辑
   无框架、无构建。所有 DOM 用 textContent 写入，不拼 innerHTML —— 模型输出
   会直接进页面，拼字符串等于把 XSS 的口子留着。
   ========================================================================== */

'use strict';

/* -------------------------------------------------------------- 基础配置 */

// 同源部署时 API 前缀为空；用 ?api=http://127.0.0.1:8011 可以指到别的后端；
// 直接双击打开 html 时默认打到本机 8011。
const API = (() => {
  const q = new URLSearchParams(location.search).get('api');
  if (q) return q.replace(/\/+$/, '');
  return location.protocol === 'file:' ? 'http://127.0.0.1:8011' : '';
})();

const DECISION = {
  auto: { text: '自动处理', cls: 'auto' },
  approve: { text: '需人工审批', cls: 'approve' },
  escalate: { text: '转人工', cls: 'escalate' },
};

const EXAMPLES = [
  'A1001 签收 12 天了，想退货',
  'A1003 收到的桃子烂了一半',
  'A1002 快递一直没动，我要退款',
  'A1004 发错货了，我要换货',
];

const $ = (id) => document.getElementById(id);
const messagesEl = $('messages');
const inputEl = $('input');
const sendEl = $('send');
const orderEl = $('orderId');
const orderHintEl = $('orderHint');
const pendingListEl = $('pendingList');
const pendingCountEl = $('pendingCount');

let busy = false;
let pollTimer = null;
let queueStream = null;
let lastOrder = '';

/* -------------------------------------------------------------- 小工具 */

function el(tag, cls, text) {
  const node = document.createElement(tag);
  if (cls) node.className = cls;
  if (text !== undefined && text !== null) node.textContent = text;
  return node;
}

function fmtMoney(n) {
  const v = Number(n);
  if (!Number.isFinite(v)) return '';
  return '¥' + v.toLocaleString('zh-CN', { minimumFractionDigits: 2, maximumFractionDigits: 2 });
}

function scrollToEnd() {
  messagesEl.scrollTop = messagesEl.scrollHeight;
}

/* -------------------------------------------------------------- 请求层 */

async function api(path, opts = {}) {
  let res;
  try {
    res = await fetch(API + path, {
      headers: { 'Content-Type': 'application/json' },
      ...opts,
    });
  } catch {
    throw new Error('连不上接口服务，确认后端已启动（默认 127.0.0.1:8011）');
  }

  const raw = await res.text();
  let data = null;
  if (raw) {
    try { data = JSON.parse(raw); } catch { data = null; }
  }

  if (!res.ok) {
    let msg = `请求失败（HTTP ${res.status}）`;
    if (data && data.detail) {
      msg = typeof data.detail === 'string' ? data.detail : JSON.stringify(data.detail);
    }
    const err = new Error(msg);
    err.status = res.status;
    throw err;
  }
  return data;
}

/* -------------------------------------------------------------- SSE 客户端 */

/**
 * 提交工单并接收节点级进度流。
 *
 * 为什么不用 `EventSource`：它只能发 GET、不能带请求头、不能带 body。
 * 提交工单必须是 `POST` + JSON body，所以 EventSource 在这里根本用不上。
 * 换成 `fetch` + `ReadableStream` 自己按帧解——多写二十行，换回对请求的完全控制
 * （也顺带解决了 SSE 无法携带 Authorization 头那个著名问题）。
 */
async function streamTicket(body, handlers) {
  let res;
  try {
    res = await fetch(API + '/tickets', {
      method: 'POST',
      headers: {
        'Content-Type': 'application/json',
        // 这一行就是全部协商：后端看到它才走流式，否则还是老的 JSON 一次性响应。
        Accept: 'text/event-stream',
      },
      body: JSON.stringify(body),
    });
  } catch {
    throw new Error('连不上接口服务，确认后端已启动（默认 127.0.0.1:8011）');
  }

  if (!res.ok || !res.body) {
    // 出错时后端走的是普通 JSON 分支（503 之类），照老规矩解析
    let msg = `请求失败（HTTP ${res.status}）`;
    try {
      const d = JSON.parse(await res.text());
      if (d.detail) msg = typeof d.detail === 'string' ? d.detail : JSON.stringify(d.detail);
    } catch {
      /* 响应体不是 JSON，就用默认文案 */
    }
    throw new Error(msg);
  }

  const reader = res.body.getReader();
  const decoder = new TextDecoder();
  let buffer = '';
  let final = null;

  for (;;) {
    const { value, done } = await reader.read();
    if (done) break;

    // stream: true 是关键——一个多字节汉字可能正好被切在两个 chunk 之间，
    // 不带它解码会得到替换字符（），而且错位会污染后面所有内容。
    buffer += decoder.decode(value, { stream: true });

    // 帧以空行分隔。一次 read() 可能刚好切在一帧中间，所以必须把残余留在 buffer 里。
    // **这是手写 SSE 解析最容易漏的一步**：不留残余的话，长帧会被截断成半截 JSON。
    let m;
    while ((m = buffer.match(/\r?\n\r?\n/))) {
      const raw = buffer.slice(0, m.index);
      buffer = buffer.slice(m.index + m[0].length);

      const ev = parseFrame(raw);
      if (!ev) continue;
      if (ev.event === 'stage') {
        if (handlers.stage) handlers.stage(ev.data);
      } else if (ev.event === 'pending') {
        if (handlers.pending) handlers.pending(ev.data);
      } else if (ev.event === 'final') {
        final = ev.data;
      } else if (ev.event === 'error') {
        throw new Error((ev.data && ev.data.message) || '处理失败');
      }
    }
  }

  // 流正常结束却没拿到 final，说明连接中途断了（代理超时、进程被杀）。
  // 静默当成功会让界面显示一句"已处理完成"，而实际什么都没算——宁可报错。
  if (!final) throw new Error('连接中断，没有收到最终结果');
  return final;
}

/** 解析一帧：`event: xxx` + 一行或多行 `data:`。 */
function parseFrame(raw) {
  let event = 'message';
  const data = [];
  raw.split(/\r?\n/).forEach((line) => {
    if (!line || line.startsWith(':')) return; // 空行和冒号开头都是注释/心跳
    const i = line.indexOf(':');
    const field = i === -1 ? line : line.slice(0, i);
    const value = i === -1 ? '' : line.slice(i + 1).replace(/^ /, '');
    if (field === 'event') event = value;
    else if (field === 'data') data.push(value);
  });
  if (!data.length) return null;
  try {
    return { event, data: JSON.parse(data.join('\n')) };
  } catch {
    return null; // 半截帧（理论上被 buffer 挡住了），丢掉总比抛异常好
  }
}

/* -------------------------------------------------------------- 消息渲染 */

function clearWelcome() {
  const w = messagesEl.querySelector('.welcome');
  if (w) w.remove();
}

function showWelcome() {
  messagesEl.textContent = '';
  const box = el('div', 'welcome');
  box.append(el('h1', null, '有什么可以帮您？'));
  box.append(el('p', null, '描述问题即可，订单号可以留空——系统会从您的话里识别。'));

  const chips = el('div', 'chips');
  EXAMPLES.forEach((text) => {
    const chip = el('button', 'chip', text);
    chip.onclick = () => {
      inputEl.value = text;
      autoGrow();
      send();
    };
    chips.append(chip);
  });
  box.append(chips);
  messagesEl.append(box);
}

function addUser(text) {
  const row = el('div', 'msg user');
  row.append(el('div', 'avatar', '我'));
  const bubble = el('div', 'bubble');
  bubble.append(el('div', 'final', text));
  row.append(bubble);
  messagesEl.append(row);
  scrollToEnd();
}

/** 三个跳动的点。流式和非流式都会用到，所以单独抽成构件而不是整行。 */
function typingDots() {
  const dots = el('div', 'typing');
  dots.append(el('i'), el('i'), el('i'));
  return dots;
}

function addError(text) {
  const row = el('div', 'msg error');
  row.append(el('div', 'avatar', '!'));
  const bubble = el('div', 'bubble');
  bubble.append(el('div', 'final', text));
  row.append(bubble);
  messagesEl.append(row);
  scrollToEnd();
}

function fallbackFinal(data) {
  if (data.status === 'pending') return '这笔退款超过自动处理上限，需要人工确认。';
  if (data.status === 'error') return '处理过程中出错了，请稍后重试。';
  return '已处理完成。';
}

function pill(text, cls) {
  return el('span', 'pill' + (cls ? ' ' + cls : ''), text);
}

/** 建一个空的助手气泡。流式和一次性共用这一个入口。 */
function assistantRow(threadId) {
  const row = el('div', 'msg assistant');
  row.dataset.thread = threadId || '';
  row.append(el('div', 'avatar', 'AI'));
  const bubble = el('div', 'bubble');
  row.append(bubble);
  messagesEl.append(row);
  scrollToEnd();
  return { row, bubble };
}

/** 把结论、标签、理由、审批卡填进气泡。流式时它会追加在步骤列表下面。 */
function fillBubble(bubble, data) {
  const finalText = data.final || fallbackFinal(data);
  bubble.append(el('div', 'final', finalText));

  // 结构化结论：决策 + 金额 + 订单，比一段自然语言好核对
  const isPending = data.status === 'pending';
  const meta = el('div', 'meta');
  const decision = DECISION[data.decision];
  if (isPending) {
    meta.append(pill('待审批', 'approve'));
  } else if (decision) {
    meta.append(pill(decision.text, decision.cls));
  }
  // 挂起时金额在审批卡里已经是大号字了，这里不再重复
  if (data.refund_amount && !isPending) meta.append(pill(fmtMoney(data.refund_amount), 'amount'));
  if (data.order_id) meta.append(pill('订单 ' + data.order_id, 'ghost'));
  if (data.rule_decision && data.rule_decision !== data.decision) {
    const r = DECISION[data.rule_decision];
    if (r) meta.append(pill('规则基线：' + r.text, 'ghost'));
  }
  if (meta.childElementCount) bubble.append(meta);

  // reason 的展示位置要挑：挂起时它已经在审批卡里，别再抄一遍；
  // 其余情况若 final 已经包含它，也不重复。
  if (data.reason && !isPending && !finalText.includes(data.reason)) {
    bubble.append(el('div', 'reason', data.reason));
  }

  if (isPending && data.pending) {
    bubble.append(approvalPanel(data, bubble));
  }
}

/** 把一次 TicketOut 渲染成一张助手卡片（一次性路径：待审批队列点开、非流式调用）。 */
function addAssistant(data, opts = {}) {
  const { row, bubble } = assistantRow(data.thread_id);
  fillBubble(bubble, data);
  return row;
}

/**
 * 流式渲染：先把气泡挂上去，每来一个 stage 就往里补一行。
 *
 * 不能复用 addAssistant，因为它要求"结论已知"——而流式的全部意义恰恰是
 * 结论还没到、但过程可以看。所以这里返回一组操作句柄，由调用方按事件驱动。
 */
function addStreamingAssistant() {
  const { row, bubble } = assistantRow('');
  const steps = el('div', 'steps');
  bubble.append(steps);
  const typing = typingDots();
  bubble.append(typing);

  let closed = false;

  // 同一个节点可能因为重试或回边出现两次，按 id 就地更新而不是再插一行
  const stepNode = (id) => {
    let node = steps.querySelector(`[data-step="${CSS.escape(id)}"]`);
    if (!node) {
      node = el('div', 'step');
      node.dataset.step = id;
      node.append(el('span', 'st-dot'));
      node.append(el('span', 'st-label'));
      node.append(el('span', 'st-detail'));
      node.append(el('span', 'st-ms'));
      steps.append(node);
    }
    return node;
  };

  const stage = (ev) => {
    if (closed) return;
    const node = stepNode(ev.id);
    node.querySelector('.st-label').textContent = ev.label || ev.id;
    node.querySelector('.st-detail').textContent = ev.detail || '';
    node.querySelector('.st-ms').textContent =
      typeof ev.ms === 'number' ? Math.round(ev.ms) + 'ms' : '';
    node.classList.add('done');
    scrollToEnd();
  };

  const pending = (ev) => {
    if (closed) return;
    const p = (ev && ev.payload) || {};
    const node = stepNode('gate');
    node.querySelector('.st-label').textContent = '人工审批';
    const line = [p.item, p.amount != null ? fmtMoney(p.amount) : ''].filter(Boolean).join(' · ');
    node.querySelector('.st-detail').textContent = line ? line + '，等待审批' : '等待审批';
    node.querySelector('.st-ms').textContent = '';
    node.classList.add('wait');
    scrollToEnd();
  };

  const done = (data) => {
    if (closed) return;
    closed = true;
    typing.remove();
    // 一个步骤都没收到（极小概率）就别留一个空框
    if (!steps.childElementCount) steps.remove();
    row.dataset.thread = data.thread_id || '';
    fillBubble(bubble, data);
    scrollToEnd();
  };

  const fail = (msg) => {
    if (closed) return;
    closed = true;
    typing.remove();
    // 直接把这个气泡变成错误态，而不是再插一条：已经跑过的步骤还有信息量，
    // 另起一条反而会让人以为是两次不同的失败。
    row.classList.add('error');
    bubble.append(el('div', 'final', msg));
    scrollToEnd();
  };

  return { stage, pending, done, fail };
}

/* -------------------------------------------------------------- 审批卡 */

function approvalPanel(data, bubble) {
  const payload = (data.pending && data.pending.payload) || {};
  const box = el('div', 'approval');
  box.append(el('div', 'approval-head', '需要人工审批'));

  const body = el('div', 'approval-body');
  const orderLine = [payload.order_id || data.order_id, payload.item].filter(Boolean).join(' · ');
  if (orderLine) body.append(el('div', 'approval-line', orderLine));
  if (payload.amount != null) body.append(el('div', 'approval-amount', fmtMoney(payload.amount)));
  if (payload.reason) body.append(el('div', 'approval-reason', payload.reason));
  box.append(body);

  const comment = document.createElement('input');
  comment.className = 'approval-comment';
  comment.placeholder = '审批意见（选填，驳回时会写进最终文案）';
  comment.maxLength = 200;
  box.append(comment);

  const actions = el('div', 'approval-actions');
  const rejectBtn = el('button', 'btn reject', '驳回');
  const approveBtn = el('button', 'btn approve', '批准');
  actions.append(rejectBtn, approveBtn);
  box.append(actions);

  const run = async (action) => {
    rejectBtn.disabled = approveBtn.disabled = comment.disabled = true;
    box.classList.add('busy');
    try {
      const out = await api(`/tickets/${encodeURIComponent(data.thread_id)}/approve`, {
        method: 'POST',
        body: JSON.stringify({ action, comment: comment.value.trim() }),
      });
      box.replaceWith(approvalResult(action, comment.value.trim()));
      markResolved(bubble, out, action);
      pollPending();
    } catch (err) {
      box.classList.remove('busy');
      rejectBtn.disabled = approveBtn.disabled = comment.disabled = false;
      box.append(el('div', 'approval-error', err.message));
    }
  };

  rejectBtn.onclick = () => run('reject');
  approveBtn.onclick = () => run('approve');
  return box;
}

/** 审批完把卡片上方那句"需要人工确认"改掉——否则结论和状态会互相打脸。 */
function markResolved(bubble, out, action) {
  const finalEl = bubble.querySelector('.final');
  if (finalEl && out.final) finalEl.textContent = out.final;

  const badge = bubble.querySelector('.pill.approve');
  if (badge) {
    badge.textContent = action === 'approve' ? '已批准' : '已驳回';
    badge.className = 'pill ' + (action === 'approve' ? 'auto' : 'escalate');
  }

  // 流式那条路径里还有一行"人工审批 · 等待审批"的步骤记录。
  // 不同步改它，就会出现"上面写着等待审批、下面写着已批准"的自相矛盾——
  // 和 badge 是同一类问题，只是藏在步骤列表里更难发现。
  const waitStep = bubble.querySelector('.step.wait');
  if (waitStep) {
    waitStep.classList.remove('wait');
    waitStep.classList.add('done');
    const detail = waitStep.querySelector('.st-detail');
    if (detail) {
      detail.textContent = (detail.textContent || '').replace(
        '等待审批',
        action === 'approve' ? '已批准' : '已驳回',
      );
    }
  }

  if (out.refund_amount) {
    const meta = bubble.querySelector('.meta');
    if (meta && !meta.querySelector('.pill.amount')) {
      meta.insertBefore(pill(fmtMoney(out.refund_amount), 'amount'), meta.children[1] || null);
    }
  }
}

/** 审批结论只报"批没批 + 意见"。最终文案已经在卡片上方了，不再抄一遍。 */
function approvalResult(action, comment) {
  const box = el('div', 'approval-result ' + (action === 'approve' ? 'ok' : 'no'));
  box.append(el('div', 'ar-head', action === 'approve' ? '✓ 已批准' : '✕ 已驳回'));
  if (comment) box.append(el('div', 'ar-final', '审批意见：' + comment));
  return box;
}

/* -------------------------------------------------------------- 发消息 */

async function send() {
  const text = inputEl.value.trim();
  if (!text || busy) return;

  busy = true;
  sendEl.disabled = true;
  clearWelcome();
  addUser(text);

  inputEl.value = '';
  autoGrow();

  const view = addStreamingAssistant();
  try {
    const data = await streamTicket(
      { question: text, order_id: orderEl.value.trim() },
      { stage: view.stage, pending: view.pending },
    );
    view.done(data);
    syncOrder(data.order_id);
    if (data.status === 'pending') pollPending();
  } catch (err) {
    view.fail(err.message);
  } finally {
    busy = false;
    sendEl.disabled = false;
    inputEl.focus();
  }
}

function syncOrder(orderId) {
  if (!orderId || orderId === lastOrder) return;
  lastOrder = orderId;
  orderEl.value = orderId;
  orderHintEl.textContent = '已绑定 ' + orderId;
}

/* -------------------------------------------------------------- 待审批队列 */

function renderPending(list) {
  const items = Array.isArray(list) ? list : [];
  pendingCountEl.textContent = String(items.length);

  if (!items.length) {
    pendingListEl.textContent = '';
    pendingListEl.append(el('div', 'empty', '暂无待审批'));
    return;
  }

  pendingListEl.textContent = '';
  items.forEach((t) => {
    const payload = (t.pending && t.pending.payload) || {};
    const btn = el('button', 'pending-item');

    const top = el('div', 'pi-top');
    top.append(el('span', 'pi-order', payload.order_id || t.order_id || '—'));
    if (payload.amount != null) top.append(el('span', 'pi-amount', fmtMoney(payload.amount)));
    btn.append(top);

    btn.append(el('div', 'pi-reason', payload.reason || t.reason || t.question || ''));
    btn.onclick = () => openTicket(t.thread_id);
    pendingListEl.append(btn);
  });
}

async function pollPending() {
  try {
    const list = await api('/tickets?status=pending&limit=20');
    renderPending(list);
  } catch {
    // 轮询失败不打断聊天：接口没起的时候会一直失败，但用户还在打字
  }
}

/**
 * 待审批队列走 EventSource —— 它天生就是为"GET + 长时间接收"设计的：
 * 断线自动重连（指数退避）、带 Last-Event-ID 续传、心跳都不用自己写。
 *
 * 和上面那条工单流对照看：那边必须 POST（要带 JSON body），所以只能
 * fetch + 手解帧；这边是纯 GET，用 EventSource 少写一半代码还更稳。
 * **同一个项目里两种写法并存不是不一致，是各自用了合适的那一个。**
 */
function watchQueue() {
  const es = new EventSource(API + '/tickets/stream');
  es.addEventListener('queue', (e) => {
    try {
      renderPending(JSON.parse(e.data).items);
    } catch {
      // 解析失败就等下一帧：队列流每帧都是全量快照，丢一帧没有任何影响
    }
  });
  // 这里刻意不写 onerror：EventSource 自己会重连，手写重连反而会
  // 因为 close() 而彻底断掉。唯一需要知道的是——断线期间列表会停在旧值，
  // 恢复后自动补齐。
  return es;
}

async function openTicket(threadId) {
  // 已经渲染过的就直接滚过去，避免同一张单子在对话里出现两次
  const existing = messagesEl.querySelector(`[data-thread="${CSS.escape(threadId)}"]`);
  if (existing) {
    existing.scrollIntoView({ block: 'center', behavior: 'smooth' });
    return;
  }
  try {
    const data = await api('/tickets/' + encodeURIComponent(threadId));
    clearWelcome();
    addAssistant(data, { fromQueue: true });
  } catch (err) {
    addError(err.message);
  }
}

/* -------------------------------------------------------------- 健康检查 */

async function checkHealth() {
  const dot = $('statusDot');
  const text = $('statusText');
  try {
    const h = await api('/health');
    const mode = h.mock ? 'Mock 模型' : h.decider === 'rule' ? '规则模式' : '模型模式';
    dot.className = 'dot on';
    text.textContent = mode;
    $('healthText').textContent = `${mode} · ${h.checkpointer || 'sqlite'}`;
  } catch {
    dot.className = 'dot off';
    text.textContent = '接口未连接';
    $('healthText').textContent = '未连接 ' + (API || location.origin);
  }
}

/* -------------------------------------------------------------- 交互绑定 */

function autoGrow() {
  inputEl.style.height = 'auto';
  inputEl.style.height = Math.min(inputEl.scrollHeight, 160) + 'px';
}

inputEl.addEventListener('input', autoGrow);

inputEl.addEventListener('keydown', (e) => {
  if (e.key === 'Enter' && !e.shiftKey && !e.isComposing) {
    e.preventDefault();
    send();
  }
});

sendEl.addEventListener('click', send);

orderEl.addEventListener('input', () => {
  const v = orderEl.value.trim();
  orderHintEl.textContent = v ? '已绑定 ' + v : '未绑定订单';
});

$('newChat').addEventListener('click', () => {
  if (busy) return;
  lastOrder = '';
  orderEl.value = '';
  orderHintEl.textContent = '未绑定订单';
  showWelcome();
  inputEl.focus();
});

$('refreshPending').addEventListener('click', pollPending);

/* -------------------------------------------------------------- 启动 */

showWelcome();
checkHealth();

// 队列流的首帧是服务端连上就推的快照，所以不需要先拉一次。
// 只有浏览器不支持 EventSource 时才退回定时轮询——现在几乎所有浏览器都支持，
// 这条分支是给"万一"留的，不是为了兼容谁。
if (window.EventSource) {
  queueStream = watchQueue();
} else {
  pollPending();
  pollTimer = setInterval(pollPending, 5000);
}

// 页面切回前台时刷一次健康状态。队列不用刷——流一直连着。
document.addEventListener('visibilitychange', () => {
  if (!document.hidden) checkHealth();
});

window.addEventListener('beforeunload', () => {
  clearInterval(pollTimer);
  if (queueStream) queueStream.close();
});
