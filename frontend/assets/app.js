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

function addTyping() {
  const row = el('div', 'msg assistant');
  row.append(el('div', 'avatar', 'AI'));
  const bubble = el('div', 'bubble');
  const dots = el('div', 'typing');
  dots.append(el('i'), el('i'), el('i'));
  bubble.append(dots);
  row.append(bubble);
  messagesEl.append(row);
  scrollToEnd();
  return row;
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

/** 把一次 TicketOut 渲染成一张助手卡片。 */
function addAssistant(data, opts = {}) {
  const row = el('div', 'msg assistant');
  row.dataset.thread = data.thread_id || '';
  row.append(el('div', 'avatar', 'AI'));

  const bubble = el('div', 'bubble');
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

  row.append(bubble);
  messagesEl.append(row);
  scrollToEnd();
  return row;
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

  const typing = addTyping();
  try {
    const data = await api('/tickets', {
      method: 'POST',
      body: JSON.stringify({ question: text, order_id: orderEl.value.trim() }),
    });
    typing.remove();
    addAssistant(data);
    syncOrder(data.order_id);
    if (data.status === 'pending') pollPending();
  } catch (err) {
    typing.remove();
    addError(err.message);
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
pollPending();
pollTimer = setInterval(pollPending, 5000);

// 页面切回前台时立刻刷一次，不用等下一个 5 秒
document.addEventListener('visibilitychange', () => {
  if (!document.hidden) {
    checkHealth();
    pollPending();
  }
});

window.addEventListener('beforeunload', () => clearInterval(pollTimer));
