/* HA-VLN Replay Studio: no build dependency, no external network calls. */
'use strict';

const $ = (id) => document.getElementById(id);
const state = { episode: null, data: null, filtered: [], selected: -1,
  detail: null, tab: 'input', requestSeq: 0 };
const MAX_TEXT = 5_000_000;

function node(tag, className, value) {
  const el = document.createElement(tag);
  if (className) el.className = className;
  if (value !== undefined && value !== null) el.textContent = String(value);
  return el;
}
function add(parent, ...children) { for (const child of children) parent.append(child); return parent; }
function fmt(value) {
  if (value === undefined) return '(未记录)';
  if (typeof value === 'string') return value;
  try { return JSON.stringify(value, null, 2); } catch { return String(value); }
}
function pre(value) {
  const el = node('pre', 'json-pre', fmt(value));
  if (el.textContent.length > MAX_TEXT) el.textContent = el.textContent.slice(0, MAX_TEXT) + '\n[前端展示已截断；原始 JSON 仍可从磁盘读取]';
  return el;
}
function section(title, content, open = false) {
  const wrap = node('details', 'data-section'); wrap.open = open;
  add(wrap, node('summary', '', title), content instanceof Node ? content : pre(content));
  return wrap;
}
function message(text, bad = false) {
  const toast = $('toast'); toast.textContent = text; toast.className = 'toast' + (bad ? ' bad' : '');
  clearTimeout(message.timer);
  message.timer = setTimeout(() => { toast.className = 'toast hidden'; }, 4500);
}
async function json(path) {
  const response = await fetch(path, {cache: 'no-store'});
  if (!response.ok) {
    let text = String(response.status);
    try { text = (await response.json()).error || text; } catch {}
    throw new Error(text);
  }
  return response.json();
}
function pathFor(episode, suffix) {
  return '/api/episode/' + encodeURIComponent(episode) + '/' + suffix;
}
function frameUrl(ident, channel = 'rgb', maxEdge = 0) {
  if (!ident || !/^obs_[0-9]+$/.test(ident)) return null;
  return pathFor(state.episode, 'frame/' + ident) + '?channel=' + channel +
    (maxEdge ? '&max_edge=' + maxEdge : '');
}
function mediaUrl(ref) {
  if (!ref) return null;
  if (ref.kind === 'observation') return frameUrl(ref.observation_id, ref.sensor || 'rgb', ref.max_edge || 0);
  if (ref.kind === 'stored' && /^[a-f0-9]{64}$/.test(ref.sha256 || '')) {
    return pathFor(state.episode, 'media/' + ref.sha256);
  }
  return null;
}
function setImage(el, placeholder, url, alt) {
  el.onload = () => { placeholder.classList.add('hidden'); el.classList.remove('hidden'); };
  el.onerror = () => { el.classList.add('hidden'); placeholder.classList.remove('hidden'); };
  el.alt = alt;
  if (!url) { el.removeAttribute('src'); el.classList.add('hidden'); placeholder.classList.remove('hidden'); }
  else { el.classList.remove('hidden'); el.src = url; }
}
function label(ev) {
  if (ev.kind === 'codex') {
    return 'Codex · ' + (ev.event_type || 'event') +
      (ev.item_type ? ' · ' + ev.item_type : '');
  }
  if (ev.kind === 'api') return (ev.role === 'visual_perception' ? 'ObservationAgent' :
    ev.role === 'navigation_agent' ? 'NavigationAgent' :
    ev.role === 'local_control' ? 'LocalController' : (ev.role || 'Model')) +
    ' · ' + (ev.purpose || 'API');
  if (ev.kind === 'action') return '#'+String((ev.step ?? 0)+1)+' · '+(ev.action || 'ACTION')+
    ' · ' + (Number.isFinite(ev.distance_to_goal_m) ? '距终点 '+ev.distance_to_goal_m.toFixed(3)+' m' : '距终点未记录');
  if (ev.kind === 'tool') return (ev.tool || 'Tool') + (ev.status ? ' · ' + ev.status : '');
  if (ev.kind === 'observation') return '传感器 · ' + (ev.observation_id || '?');
  if (ev.kind === 'runtime_event') return ev.name || '运行事件';
  return ev.kind || '事件';
}
function badgeText(ev) {
  if (ev.collision || (ev.kind === 'observation' && ev.collision_frame)) return '碰撞';
  if (ev.kind === 'codex') return 'CODEX';
  if (ev.kind === 'api') return ev.cache_hit ? '缓存' :
    ev.success === false ? '失败' : ev.role === 'navigation_agent' ? 'NAV' : 'VLM';
  if (ev.kind === 'action') return 'ACTION';
  if (ev.kind === 'tool') return 'TOOL';
  return 'EVENT';
}
function isIssue(ev) {
  return ev.collision === true || (ev.kind === 'observation' && ev.collision_frame) || (ev.kind === 'codex' &&
      (ev.error === true ||
       /failed|error|cancelled/i.test(
         [ev.event_type, ev.status].filter(Boolean).join(' ')))) ||
    (ev.kind === 'api' && ev.success === false) ||
    (ev.kind === 'tool' && /(BLOCKED|PARTIAL|ERROR|ATTENTION|INVALID|UNAVAILABLE)/.test(ev.status || '')) ||
    (ev.kind === 'runtime_event' && /error|budget|failure|liveness/i.test(ev.name || ''));
}
function filterItems() {
  if (!state.data) return;
  const mode = $('modeSelect').value;
  const q = $('searchBox').value.toLowerCase().trim();
  const events = state.data.events;
  state.filtered = events.filter(ev => {
    if (mode === 'api' && ev.kind !== 'api') return false;
    if (mode === 'codex' && ev.kind !== 'codex') return false;
    if (mode === 'action' && ev.kind !== 'action') return false;
    if (mode === 'collision' && !(ev.kind === 'action' && ev.collision)) return false;
    if (mode === 'issues' && !isIssue(ev)) return false;
    if (q && !(label(ev)+' '+JSON.stringify(ev)).toLowerCase().includes(q)) return false;
    return true;
  }).map(ev => ev.sequence);
  $('eventCounter').textContent = state.filtered.length + ' / ' + events.length;
  $('scrubber').max = String(Math.max(0, state.filtered.length-1));
  $('jumpInput').max = String(Math.max(1, state.filtered.length));
  renderList();
  if (state.filtered.length) {
    let position = state.filtered.indexOf(state.selected);
    if (position < 0) {
      // For a Codex-only run, open the first verifiably linked observe()
      // image rather than an ungrounded thread.started event with no frame.
      if (mode === 'codex' && state.selected < 0)
        position = state.filtered.findIndex(i =>
          events[i].linked_tool === 'observe' &&
          events[i].event_type === 'item.completed' &&
          !!events[i].observation_id);
      if (position < 0)
        position = state.filtered.findIndex(i => i >= state.selected);
      if (position < 0) position = state.filtered.length-1;
    }
    selectIndex(state.filtered[position]);
  } else {
    state.selected = -1;
    state.detail = null;
    state.requestSeq++;
    $('poseStrip').textContent = $('executionSummary').textContent = '';
    $('mediaGallery').replaceChildren();
    $('mediaNote').textContent = '';
    $('positionText').textContent = '没有匹配的事件';
    $('eventTitle').textContent = '';
    $('afterSource').textContent = $('rgbSource').textContent = '';
    document.querySelectorAll('.collision-frame').forEach(el => el.classList.remove('collision-frame'));
    $('detailsBody').replaceChildren(node('p','muted','当前筛选没有事件。'));
    setImage($('rgbImg'), $('rgbMissing'), null, '');
    setImage($('depthImg'), $('depthMissing'), null, '');
    setImage($('afterImg'), $('afterMissing'), null, '');
  }
}
function renderList() {
  const list = $('eventList'); list.replaceChildren();
  const fragment = document.createDocumentFragment();
  for (let order = 0; order < state.filtered.length; order++) {
    const index = state.filtered[order], ev = state.data.events[index];
    const btn = node('button', 'timeline-entry' +
      (index === state.selected ? ' selected' : '') + (isIssue(ev) ? ' issue' : ''));
    btn.type = 'button';
    const head = node('div','timeline-head');
    add(head, node('span', 'event-index', String(order + 1).padStart(3,'0')),
      node('span', 'kind-badge ' + (isIssue(ev) ? 'warn' : ''), badgeText(ev)));
    add(btn, head, node('div','timeline-title', label(ev)));
    const sub = ev.observation_id || ev.after_id ||
      ev.decision_id || ev.tool_call_id || '';
    if (sub) btn.append(node('div', 'timeline-sub', sub));
    btn.addEventListener('click', () => selectIndex(index));
    fragment.append(btn);
  }
  list.append(fragment);
}
async function selectIndex(index) {
  if (!state.data || index < 0 || index >= state.data.events.length) return;
  state.selected = index;
  const pos = state.filtered.indexOf(index);
  $('scrubber').value = String(Math.max(0, pos));
  $('jumpInput').value = String(pos + 1);
  $('positionText').textContent = (pos + 1) + ' / ' + state.filtered.length;
  const ev = state.data.events[index];
  $('eventTitle').textContent = label(ev);
  $('visualLabel').textContent = ev.observation_id || ev.after_id || '—';
  $('detailTitle').textContent = label(ev);
  $('detailType').textContent = badgeText(ev);
  document.querySelectorAll('.timeline-entry').forEach((el, order) => {
    el.classList.toggle('selected', state.filtered[order] === index);
  });
  const active = document.querySelector('.timeline-entry.selected');
  if (active) active.scrollIntoView({block:'nearest'});
  // Codex images are shown ONLY if the server verified the actual
  // tool call against Habitat's ordered tools.jsonl receipts.
  let frame = ev.observation_id || null;
  if (!frame && ev.kind !== 'codex') {
    for (let i=index-1; i>=0; i--) {
      if (state.data.events[i].observation_id) {
        frame = state.data.events[i].observation_id; break;
      }
    }
  }
  $('rgbSource').textContent = (frame || '') + (ev.collision_frame ? ' · 碰撞帧' : '');
  $('afterSource').textContent = (ev.after_id || '') + (ev.after_collision_frame ? ' · 碰撞帧' : '');
  $('rgbImg').closest('.frame-box').classList.toggle('collision-frame', ev.collision_frame === true);
  $('afterImg').closest('.frame-box').classList.toggle('collision-frame', ev.after_collision_frame === true);
  setImage($('rgbImg'), $('rgbMissing'), frameUrl(frame), '当前真实 RGB ' + frame);
  setImage($('depthImg'), $('depthMissing'), frameUrl(frame,'depth'), '当前 Depth ' + frame);
  setImage($('afterImg'), $('afterMissing'), frameUrl(ev.after_id || null),
    '动作执行后的 RGB');
  $('mediaGallery').replaceChildren();
  $('mediaNote').textContent = '';
  $('executionSummary').textContent = '读取中…';
  $('poseStrip').textContent = ev.observation_id ? 'Observation: ' + ev.observation_id : '当前帧来自最近已记录的观察';
  const seq = ++state.requestSeq;
  try {
    const detail = await json(pathFor(state.episode, 'event/' + index));
    if (seq !== state.requestSeq) return;
    state.detail = detail;
    renderDetail(detail);
  } catch (e) {
    if (seq !== state.requestSeq) return;
    $('detailsBody').replaceChildren(node('p','error-text','载入失败：'+e.message));
    $('executionSummary').textContent = e.message;
  }
}
function move(delta) {
  if (!state.filtered.length) return;
  const current = state.filtered.indexOf(state.selected);
  const next = Math.max(0, Math.min(state.filtered.length-1, current + delta));
  selectIndex(state.filtered[next]);
}
function mediaCard(ref, i) {
  const card = node('figure','media-card');
  const url = mediaUrl(ref);
  if (url) {
    const img = node('img'); img.src = url; img.loading = 'lazy';
    img.alt = '模型输入图片 ' + (i+1);
    img.addEventListener('click', () => window.open(img.src, '_blank', 'noopener'));
    card.append(img);
  } else card.append(node('div','media-placeholder','图片未记录或无法还原'));
  const suffix = ref.kind === 'observation' ?
    (ref.observation_id + ' · ' + (ref.sensor || 'rgb').toUpperCase()) :
    ref.kind === 'stored' ? '原始发送图片' : '不可用';
  card.append(node('figcaption','', '#'+(i+1)+' · '+suffix));
  return card;
}
function prettyContext(value) {
  try { return JSON.parse(value); } catch { return value; }
}
function inputView(row) {
  const wrap = node('div','detail-stack');
  const messages = row.messages || [];
  const replay = row.replay;
  if (!replay || replay.incomplete) {
    wrap.append(node('p','notice',
      '旧运行或采集不完整：部分历史对话、发送图片与响应 Schema 无法从旧日志中恢复。不会补造模型输入。'));
  }
  const system = messages.find(m => m.role === 'system');
  const user = messages.find(m => m.role === 'user');
  if (system) wrap.append(section('System Prompt · 原文',
                                   system.content, true));
  if (user) wrap.append(section('User Context · 实际发送的 JSON 文本',
                                 prettyContext(user.content), true));
  if (replay) {
    if (replay.request_parameters)
      wrap.append(section('请求参数 / Response Schema', replay.request_parameters));
    const history = replay.prior_messages || [];
    if (history.length) {
      const group = node('div', 'history-stack');
      history.forEach((turn,i) => {
        const messageBox = node('div','history-message');
        const content = turn.content;
        if (typeof content === 'string') messageBox.append(pre(prettyContext(content)));
        else if (Array.isArray(content)) {
          for (const part of content) {
            if (part.type === 'text') messageBox.append(pre(prettyContext(part.text)));
            if (part.type === 'image_url' && part.image_url?.replay_media) {
              messageBox.append(mediaCard(part.image_url.replay_media, i));
            }
          }
        }
        group.append(section('历史消息 ' + (i+1) + ' · ' + (turn.role || '?'),
                             messageBox, false));
      });
      wrap.append(section('完整历史对话 · ' + history.length + ' 条', group));
    } else wrap.append(node('p','muted','本次请求无先前对话消息。'));
    const media = replay.current_media || [];
    if (media.length) {
      const gallery = node('div','media-gallery');
      media.forEach((ref, i) => gallery.append(mediaCard(ref,i)));
      wrap.append(section('当前 User 消息附带图片 · '+media.length+' 张', gallery, true));
    }
  }
  return wrap;
}
function outputView(row) {
  const wrap = node('div','detail-stack');
  const status = node('div', 'output-status ' + (row.success === false ? 'error-text' : ''));
  status.textContent = 'API '+(row.success ? '成功' : '失败') +
    ' · ' + (row.model || '未知模型') +
    ' · ' + (row.seconds == null ? '延迟未知' : Number(row.seconds).toFixed(2) + 's');
  wrap.append(status);
  wrap.append(section('原始模型响应（未加工）', row.raw_response, true));
  wrap.append(section('解析并校验的结果', row.result, true));
  if (row.error || row.validation_error_type)
    wrap.append(section('错误 / Schema 校验信息', {
      error:row.error, detail:row.error_detail,
      validation_error_type:row.validation_error_type,
      field:row.validation_field, normalization:row.response_normalization,
      repair:row.repair_result, retry:row.retry_scheduled,
      fallback:row.fallback_reason
    }, true));
  wrap.append(section('模型 / Tokens / 传输信息', {
    role:row.role, purpose:row.purpose, model:row.model,
    response_model:row.response_model, usage:row.usage,
    finish_reason:row.finish_reason, endpoint_id:row.endpoint_id,
    attempt_number:row.attempt_number, completion_request_id:row.completion_request_id,
    cache_hit:row.cache_hit, request_body_sha256:row.request_body_sha256
  }));
  return wrap;
}
function renderDetail(detail) {
  const ev = state.data.events[detail.event.sequence], row = detail.record || {};
  const body = $('detailsBody'); body.replaceChildren();
  const media = row.replay?.current_media || [];
  const gallery = $('mediaGallery');
  gallery.replaceChildren();
  const spatial = detail.spatial;
  if (spatial?.observation_id) {
    body.append(section('该观测时刻的 RGB-D 空间记忆', spatial, false));
    if (spatial.grid_cells) {
      const card = mediaCard({kind:'observation', observation_id:spatial.observation_id, sensor:'bev'}, 0);
      card.querySelector('img').alt = '当前观测时刻的俯视地图';
      card.querySelector('figcaption').textContent = spatial.observation_id+' · BEV · '+spatial.quality;
      if (spatial.map_evidence?.length) {
        const list = document.createElement('ul');
        for (const entry of spatial.map_evidence) {
          const label = document.createElement('li');
          const kind = entry.kind === 'observed_surface' ? '观测表面' : '观察位置';
          label.textContent = `#${entry.id} · ${kind} · ${entry.observation_id} · ${entry.text}`;
          list.append(label);
        }
        card.append(list);
      }
      gallery.append(card);
      if (spatial.raster_version === 2) {
        const select = document.createElement('select');
        select.setAttribute('aria-label','空间地图调试图层');
        const choices = [['bev','融合地图'],['metric_depth','线性米制深度'],['bev_clearance','机器人中心可通行区域'],['bev_diff','本帧变化与冲突']];
        if (spatial.local_submap?.body) choices.push(['bev_local','失锁期间的独立局部地图']);
        if (spatial.world_from_camera) choices.push(['bev_cloud','单帧米制点云']);
        if (!spatial.skip_reason) choices.push(['bev_class','单帧地面、障碍与自由证据']);
        for (const [value,title] of choices) select.add(new Option(title,value));
        select.onchange = () => {
          const img = card.querySelector('img');
          img.src = frameUrl(spatial.observation_id,select.value);
          img.alt = select.selectedOptions[0].text;
        };
        card.prepend(select);
      }
    }
  }
  media.forEach((ref, i) => gallery.append(mediaCard(ref,i)));
  // Historical runs may have returned only RGB.
  const returnedView = ev.linked_tool === 'observe' ? ev.observation_id : ev.returned_observation_id;
  if (ev.kind === 'codex' && ev.event_type === 'item.completed' && returnedView) {
    gallery.append(mediaCard({kind:'observation',
      observation_id:returnedView, sensor:'rgb'}, 0));
    if (ev.depth_sent === true)
      gallery.append(mediaCard({kind:'observation',
        observation_id:returnedView, sensor:'depth'}, 1));
  }
  if (ev.kind === 'action' && detail.decision?.observation_id) {
    for (const [i, sensor] of ['rgb', 'depth'].entries())
      gallery.append(mediaCard({kind:'observation', observation_id:detail.decision.observation_id, sensor}, i));
  }
  $('mediaNote').textContent = ev.kind === 'api' ?
    (row.replay ? media.length + ' 张当前图片，历史图片见输入' :
    '历史日志未记录完整发送图片') :
    ev.kind === 'codex' ?
      (ev.returned_observation_id ? '本次 step() 向 Codex 返回的 RGB 和 Depth' :
       ev.linked_tool === 'observe' && ev.observation_id ?
        (ev.depth_sent === true ?
         '本次 observe() 实际向 Codex 返回 RGB + Depth 两张图片' :
         '本次 observe() 只向 Codex 返回 RGB；右侧 Depth 为离线分析画面') :
       ev.linked_tool === 'step' && ev.observation_id ?
        (ev.event_type === 'item.started' ? '本次 step() 开始时的画面' : '本次 step() 的动作记录，未记录返回图像') :
        '该 Codex 事件没有经过验证的图像关联，不展示猜测的画面') :
    detail.decision?.observation_id ? '模型作出本批动作决策时参考的 RGB 和深度图' : '';
  const output = $('executionSummary');
  if (ev.kind === 'codex') {
    output.textContent = 'Codex CLI · ' + (row.type || 'event') +
      '（独立会话事件，不代表导航成功）';
    $('poseStrip').textContent = ev.linked_tool ?
      'Codex ' + ev.linked_tool + ' · 核验工具回执 ' + (ev.tool_call_id || '') +
      (ev.observation_id ? ' · Frame ' + ev.observation_id : '') :
      'Codex 独立日志 · 该事件无可核验的帧关联';
    const item = row.item && typeof row.item === 'object' ? row.item : {};
    const isTool = item.type === 'mcp_tool_call';
    if (state.tab === 'input') {
      // The CLI event stream does not include per-turn system envelopes.
      // Display the one-time configured prompt at session start only.
      if (row.type === 'thread.started' && state.data.codex_prompt) {
        const system = state.data.codex_run_status?.prompt_kind === 'model_instructions_file';
        body.append(section(system ? '会话 System Instructions · 配置文件原文' :
          '会话启动 Prompt · 原文（历史版本）',
          state.data.codex_prompt, false));
      }
      if (isTool) {
        // A completed item includes both arguments and result. Only arguments
        // belong in Input; the result must never leak into this tab.
        body.append(section('MCP 工具调用 · 实际参数', {
          server:item.server, tool:item.tool,
          arguments:item.arguments === undefined ? null : item.arguments
        }, true));
        body.append(node('p','muted',
          '这里只能确认 MCP 工具调用参数；Codex 内部每次模型推理的完整请求消息没有被 CLI 事件公开。'));
      } else {
        body.append(node('p','muted',
          '本事件没有独立的可重建模型请求输入。CLI 事件不是原始模型请求报文。'));
        if (row.type === 'thread.started')
          body.append(section('会话标识', {thread_id:row.thread_id}));
      }
    } else if (state.tab === 'output') {
      if (isTool) {
        if (row.type === 'item.completed' || row.type === 'item.failed') {
          body.append(section('MCP 工具执行结果', {
            status:item.status, error:item.error,
            result:item.result === undefined ? null : item.result
          }, true));
        } else body.append(node('p','muted',
          '此事件是工具调用开始，尚无执行结果；请选择对应 item.completed。'));
      } else if (item.type === 'agent_message') {
        body.append(section('Codex 模型消息', {text:item.text, status:item.status}, true));
      } else if (row.type === 'turn.completed') {
        body.append(section('模型 Turn 用量', row.usage || {}, true));
      } else {
        body.append(section('Codex 事件输出 / 状态', {
          type:row.type, status:row.status, error:row.error,
          message:row.message, item:item.type ? {
            type:item.type, status:item.status, error:item.error,
            text:item.text
          } : null
        }, true));
      }
    } else {
      body.append(section('Codex 完整原始事件（返回图像二进制在网页中省略）',
        row, true));
    }
  } else if (ev.kind === 'api') {
    output.textContent = (row.success ? '模型请求成功' : '模型请求失败') +
      ' · ' + (row.model || '') +
      (row.error ? ' · '+row.error : '') +
      (row.cache_hit ? ' · 命中缓存（未发送 HTTP 请求）' : '');
    const id = ev.observation_id || '';
    if (id) $('poseStrip').textContent = '推理绑定帧：' + id +
      ' · decision_id: ' + (row.decision_id || '—') +
      ' · request #' + (row.request_number ?? 'cache');
    if (state.tab === 'input') body.append(inputView(row));
    else if (state.tab === 'output') body.append(outputView(row));
    else body.append(section('api.jsonl · 完整原始记录', row, true));
  } else {
    const pose = row.pose_after || row.pose || {};
    $('poseStrip').textContent = 'Action #'+((row.step ?? -1)+1) +
      (pose.stance_id ? ' · Stance '+pose.stance_id : '') +
      (typeof pose.pitch_deg === 'number' ? ' · Pitch '+pose.pitch_deg+'°' : '') +
      (typeof pose.heading === 'number' ? ' · Yaw '+(pose.heading*180/Math.PI).toFixed(1)+'°' : '');
    if (ev.kind === 'action') {
      output.textContent = (row.action || '动作') +
        ' · Input '+(ev.observation_id || '—')+
        ' → Output '+(ev.after_id || '—')+
        ' · '+(row.safety?.status || '未记录检查');
    } else if (ev.kind === 'tool') {
      output.textContent = (row.call?.tool || '工具') +
        ' · ' + (row.result?.status || '无返回状态');
    } else output.textContent = label(ev);
    if (ev.kind === 'tool') {
      if (state.tab === 'input')
        body.append(section('工具调用参数（不含执行结果）', row.call || {}, true));
      else if (state.tab === 'output')
        body.append(section('工具执行结果（不含调用参数）', row.result || {}, true));
      else body.append(section('工具完整原始记录', row, true));
    } else if (ev.kind === 'action') {
      if (detail.decision) {
        const d = detail.decision, cue = d.route_cue;
        body.append(section('模型决策依据' + (d.observation_id ? ' · '+d.observation_id : ''), d.evidence, true));
        if (cue) body.append(section('路线线索核对', {
          '指令原文': cue.instruction, '实际观察': cue.observed,
          '模型判断': {matched:'符合', uncertain:'未确认', mismatch:'不符'}[cue.match]
        }, true));
      }
      if (state.tab === 'input') {
        body.append(section('原子动作 / 执行前关联信息', {
          step:row.step, action:row.action, tool_call_id:row.tool_call_id,
          origin:row.origin, input_file:row.input_file
        }, true));
      } else if (state.tab === 'output') {
        body.append(section('原子动作 / 执行后信息', {
          step:row.step, action:row.action, post_file:row.post_file,
          collision:ev.collision ?? null, distance_to_goal_m:ev.distance_to_goal_m ?? null,
          motion_feedback:row.motion_feedback,
          pose_after:row.pose_after, safety:row.safety
        }, true));
      } else body.append(section('完整原子动作原始记录', row, true));
    } else body.append(section('事件记录', row, true));
  }
}
function scoreNumber(value, decimals = 4) {
  return typeof value === 'number' && Number.isFinite(value) ?
    value.toFixed(decimals) : '—';
}
function scoreRate(value) {
  return typeof value === 'number' && Number.isFinite(value) ?
    (value * 100).toFixed(2) + '%' : '—';
}
function renderScoring(scoring) {
  const combined = scoring?.scope === 'pooled_validation';
  $('scoringHeading').textContent = combined ? 'HA-VLN 2.0 · Seen + Unseen 合并 Score' : 'HA-VLN 2.0 · 本地评测 Score';
  const scored = scoring && scoring.status === 'scored';
  const metrics = scored ? scoring.metrics : scoring?.available_run_metrics;
  $('officialScore').textContent = scored ? scoreNumber(scoring.score, 5) : '—';
  const episodeMeasured = scoring?.observed_episode || null;
  const components = scoring?.components || {};
  const measured = Boolean(episodeMeasured ||
    Object.values(components).some(x => x && typeof x.value === 'number'));
  const partial = scoring?.status === 'partial_metrics' || (!scored && measured);
  $('scoreStatus').textContent = scored ?
    (scoring?.reconstructed_from_observed_episodes ?
      '已按逐任务实测记录复算' : '本地复算 · 非官方成绩') :
    partial ? '已采集部分真实指标' :
    scoring?.status === 'invalid_metrics' ? '评测数据无效' : '缺少评测数据';
  $('scoreStatus').classList.toggle('warning', !scored);
  $('scoreSR').textContent = scoreRate(metrics?.SR);
  $('scoreNE').textContent = scoreNumber(metrics?.NE, 3);
  $('scoreCR').textContent = scoreRate(metrics?.CR);
  $('scoreTCR').textContent = scoreNumber(metrics?.TCR, 3);
  $('scoreNavigation').textContent = scored ? scoreNumber(scoring.navigation, 6) : '—';
  $('scoreSocial').textContent = scored ? scoreNumber(scoring.social, 6) : '—';
  $('scoreFactor').textContent = scored ? scoreNumber(scoring.social_factor, 6) : '—';
  $('scoreProvenance').textContent = scored ?
    '评分依据：' + (scoring.imported_from || '独立 Habitat 评测') +
      ' · ' + (scoring.scope === 'imported_split_metrics' ?
        '已导入聚合指标' : '逐 Episode 真实仿真测量') +
      (scoring.collision_reference_source ?
        ' · 使用公开验证集参考碰撞表' : '') +
      ' · 不是 CodaBench 官方排行榜成绩' :
    partial ? '已记录 Habitat 真实物理测量；缺少目标或碰撞基准时不计算综合 Score。'
    : '当前打开的轨迹没有独立仿真评测数据；旧日志无法从画面或模型输出恢复真实评分。';
  const component = key => components[key] && typeof components[key].value === 'number'
    ? scoreNumber(components[key].value, 3) : '—';
  const observedBits = [];
  if (component('NE_m_observed') !== '—')
    observedBits.push('实测 NE 均值 ' + component('NE_m_observed') + ' m');
  if (component('arrival_success_rate_observed') !== '—')
    observedBits.push('实测到达率 ' + scoreRate(components.arrival_success_rate_observed.value));
  if (component('raw_collisions_mean_observed') !== '—')
    observedBits.push('原始碰撞均值 ' + component('raw_collisions_mean_observed'));
  if (component('path_length_m_observed') !== '—')
    observedBits.push('路径长度均值 ' + component('path_length_m_observed') + ' m');
  if (component('simulator_steps_mean_observed') !== '—')
    observedBits.push('仿真步数均值 ' + component('simulator_steps_mean_observed'));
  $('scoreObserved').hidden = !observedBits.length;
  $('scoreObserved').textContent = observedBits.join(' · ') +
    (observedBits.length ? '（真实采集，非官方重放评分）' : '');
  const coverage = Object.entries(components).filter(([, c]) =>
    c && c.episodes > 0 && c.episodes < scoring?.requested_episodes);
  if (coverage.length) {
    const names = {NE_m_observed: 'NE', arrival_success_rate_observed: '到达率',
      raw_collisions_mean_observed: '原始碰撞', path_length_m_observed: '路径长度',
      simulator_steps_mean_observed: '仿真步数'};
    $('scoreObserved').textContent += ' · 实测覆盖 ' + coverage.map(([key, c]) =>
      (names[key] || key) + ' ' + c.episodes + '/' + scoring.requested_episodes).join('，');
  }
  $('scoreCoverage').textContent =
    (combined ? 'Seen + Unseen' : scoring?.split || state.data?.scoring_split || '') +
    (typeof scoring?.captured_complete === 'number' ?
      ' · 轨迹完整 ' + scoring.captured_complete + '/' +
        (scoring.requested_episodes || '?') + ' Episode' : '') +
    (scoring?.evaluated_episodes ?
      ' · 纳入评分 ' + scoring.evaluated_episodes + ' 个' :
      measured ? ' · 完整 Score 暂不可用' : ' · 无已验证评分样本');
  $('scoringLimitations').textContent = (scoring?.limitations || [
    '仅保存动作与 RGB-D 的运行轨迹无法直接计算 SR、NE、CR、TCR。'
  ]).join('；');
  const evidence = $('episodeMetricEvidence');
  evidence.replaceChildren();
  const one = scoring?.per_episode;
  if (one && typeof one === 'object') {
    const header = node('strong','','本 Episode 的独立评测依据');
    const table = node('div','single-metric-row');
    [['是否无额外碰撞成功', one.SR ? '是' : '否'],
      ['终点误差', scoreNumber(one.NE,3)+' m'],
      ['调整后人体碰撞', scoreNumber(one.TCR,2)],
      ['是否发生额外碰撞', one.CR ? '是' : '否']].forEach(([key,value]) => {
        const item = node('div');
        item.append(node('small','',key), node('strong','',value));
        table.append(item);
      });
    evidence.append(header,table);
  }
  if (episodeMeasured) {
    const raw = episodeMeasured.final_metrics || {};
    const details = [];
    const metricValue = value => typeof value === 'number' ? scoreNumber(value, 3) : '—';
    if (typeof episodeMeasured.navigation_error_m === 'number')
      details.push(['终点真实距离', metricValue(episodeMeasured.navigation_error_m) + ' m']);
    if (typeof episodeMeasured.success === 'boolean')
      details.push(['Habitat 到达状态', episodeMeasured.success ? '到达' : '未到达']);
    if (typeof episodeMeasured.collisions_count === 'number')
      details.push(['真实碰撞次数（原始）', metricValue(episodeMeasured.collisions_count)]);
    if (typeof episodeMeasured.reference_collision_count === 'number')
      details.push(['参考碰撞扣减数', metricValue(episodeMeasured.reference_collision_count)]);
    if (typeof raw.path_length === 'number')
      details.push(['真实路径长度', metricValue(raw.path_length) + ' m']);
    if (typeof raw.spl === 'number')
      details.push(['Habitat SPL（仅本地）', metricValue(raw.spl)]);
    if (typeof raw.steps_taken === 'number')
      details.push(['仿真执行步数', metricValue(raw.steps_taken)]);
    if (details.length) {
      const header = node('strong','','本 Episode 的 Habitat 真实采集数据');
      const grid = node('div','single-metric-row');
      details.forEach(([key, value]) => {
        const item = node('div');
        item.append(node('small','',key), node('strong','',value));
        grid.append(item);
      });
      evidence.append(header, grid);
      evidence.append(node('small','muted',
        '记录的是本地闭环仿真测量；参考碰撞由公开验证集标注补齐（仅在可用时），不等同于 CodaBench 重放结果。'));
    }
  }
  if (!one && !episodeMeasured) {
    evidence.append(node('p','muted',
      '本 Episode 没有真实仿真评测记录；不能从 STOP 或图像变化推断是否成功。'));
  }
}
async function calculateScorePreview() {
  const values = ['SR','NE','CR','TCR'].map(key => $('calc'+key).value.trim());
  if (values.some(v => v === '')) {
    $('calcResult').textContent = '请填写全部四项指标，空值不能当作 0。';
    return;
  }
  const params = new URLSearchParams();
  ['sr','ne','cr','tcr'].forEach((key,i) => params.set(key, values[i]));
  $('calcResult').textContent = '计算中…';
  try {
    const response = await json('/api/score/calculate?' + params.toString());
    const c = response.calculation;
    $('calcResult').textContent = '试算 Score = ' + scoreNumber(c.score, 6) +
      ' · Navigation ' + scoreNumber(c.navigation, 5) +
      ' · Social ' + scoreNumber(c.social, 5) + '（非官方）';
  } catch(e) {
    $('calcResult').textContent = '计算失败：' + e.message;
  }
}
function renderCodexUsage(usage) {
  const details = $('codexUsageDetails');
  const summary = $('codexUsageSummary');
  details.hidden = !usage || !usage.tokens;
  summary.textContent = '';
  $('codexUsageBreakdown').textContent = '';
  if (!usage || !usage.tokens) return;
  const tokens = usage.tokens;
  const count = v => Number.isInteger(v) ? v.toLocaleString('zh-CN') : '未知';
  const lines = [
    'Token 统计状态：' + (tokens.status || 'unavailable'),
    '输入：' + count(tokens.input_tokens),
    '其中命中缓存：' + count(tokens.cached_input_tokens),
    '未命中缓存输入：' + count(tokens.non_cached_input_tokens),
    '输出（含推理）：' + count(tokens.output_tokens),
    '其中推理：' + count(tokens.reasoning_output_tokens),
    '总量（输入+输出）：' + count(tokens.total_tokens),
    '完成的 Codex turns：' + count(tokens.turns_completed) +
      '，失败：' + count(tokens.turns_failed) +
      '，带用量记录：' + count(tokens.turns_with_usage),
    '完成的 MCP 工具调用：' + count(tokens.mcp_tool_calls_completed),
    '',
    '订阅额度（只读账户级快照；不是 Token 账单）'
  ];
  const delta = usage.quota?.delta?.by_limit || {};
  let windowCount = 0;
  for (const [limit, windows] of Object.entries(delta)) {
    for (const [role, w] of Object.entries(windows)) {
      const duration = w.window_duration_minutes;
      const label = duration === 300 ? '5 小时' :
        duration === 10080 ? '每周' : duration + ' 分钟';
      const change = w.status === 'comparable' ?
        '+' + w.consumed_percentage_points + ' 个百分点' : '不可比较（额度窗口变化/重置）';
      lines.push(limit + ' · ' + label + ' · ' + role + ': ' +
        w.remaining_before_percent + '% → ' + w.remaining_after_percent +
        '% 剩余；消耗 ' + change);
      windowCount++;
    }
  }
  if (!windowCount) lines.push('无法读取或比较额度快照；可检查 codex_usage.json 中的原因。');
  lines.push('注意：额度变化可能包含同一账号在运行期间其他任务的消耗；额度与 Token 不做固定比例换算。');
  $('codexUsageBreakdown').textContent = lines.join('\n');
  summary.textContent = 'Codex ' + count(tokens.total_tokens) + ' tokens' +
    (tokens.status === 'complete' ? '' : '（统计不完整）');
}

async function loadEpisode(id) {
  state.episode = id; state.selected = -1; state.detail = null;
  state.data = null; state.filtered = [];
  const seq = ++state.requestSeq;
  $('eventList').replaceChildren(node('p','muted pad','正在读取回放索引…'));
  try {
    const data = await json(pathFor(id,'timeline'));
    if (seq !== state.requestSeq) return;
    state.data = data;
    const meta = state.data.metadata || {}, sum = state.data.summary || {};
    renderScoring(state.data.scoring);
    renderCodexUsage(state.data.codex_usage);
    $('instruction').textContent = meta.instruction || '该 episode 未记录任务文本';
    $('totalActions').textContent = '动作 '+state.data.counts.actions;
    $('totalApis').textContent = 'API '+state.data.counts.api;
    $('totalTools').textContent = '工具 '+state.data.counts.tools;
    $('stopReason').textContent = '结束 '+(sum.finish_reason || sum.stop_reason || state.data.failure?.error_type || '未知');
    $('orderBadge').textContent = state.data.codex_independent_timeline ?
      'Habitat / Codex 独立事件流' :
      state.data.precise_order ? '精确因果时间线' : '旧日志 · 近似顺序';
    $('orderBadge').classList.toggle('warning',
      !state.data.precise_order || state.data.codex_independent_timeline);
    $('modeSelect').value = state.data.counts.actions ? 'action' :
      state.data.counts.codex ? 'codex' : state.data.counts.api ? 'api' : 'all';
    filterItems();
  } catch(e) { if (seq === state.requestSeq) message('无法读取 Episode：'+e.message, true); }
}

function filterEpisodes(episodes, outcomes) {
  const ids = episodes.filter(id =>
    (!$('notArrived').checked || outcomes[id]?.arrived === false) &&
    (!$('hadCollision').checked || outcomes[id]?.had_collision === true));
  const select = $('episodeSelect');
  select.replaceChildren(...ids.map(id => new Option(id, id)));
  select.disabled = !ids.length;
  $('episodeEmpty').hidden = Boolean(ids.length);
  $('app').classList.toggle('no-episodes', !ids.length);
  $('episodeCount').textContent = ids.length + ' / ' + episodes.length + ' 个场景';
  if (ids.includes(state.episode)) {
    select.value = state.episode;
  } else if (ids.length) {
    return loadEpisode(ids[0]);
  } else {
    state.requestSeq++;
    state.episode = state.data = state.detail = null;
    state.selected = -1;
    state.filtered = [];
  }
}
async function init() {
  try {
    const found = await json('/api/episodes');
    const select = $('episodeSelect');
    if (!found.episodes.length) throw new Error('没有找到 episode');
    const updateEpisodes = () => filterEpisodes(found.episodes, found.outcomes || {});
    $('notArrived').addEventListener('change', updateEpisodes);
    $('hadCollision').addEventListener('change', updateEpisodes);
    select.addEventListener('change', () => loadEpisode(select.value));
    $('modeSelect').addEventListener('change', filterItems);
    $('calcButton').addEventListener('click', calculateScorePreview);
    $('searchBox').addEventListener('input', filterItems);
    $('scrubber').addEventListener('input', () => {
      if (state.filtered.length) selectIndex(state.filtered[Number($('scrubber').value)]);
    });
    $('firstBtn').onclick = () => move(-1e9);
    $('lastBtn').onclick = () => move(1e9);
    $('prevBtn').onclick = () => move(-1);
    $('nextBtn').onclick = () => move(1);
    $('jumpBtn').onclick = () => {
      const value = Number($('jumpInput').value);
      if (Number.isInteger(value) && value >= 1 && value <= state.filtered.length)
        selectIndex(state.filtered[value-1]);
      else message('输入范围内的事件编号', true);
    };
    $('jumpInput').addEventListener('keydown', e => { if (e.key === 'Enter') $('jumpBtn').click(); });
    document.querySelectorAll('.tab').forEach(tab => tab.addEventListener('click', () => {
      state.tab = tab.dataset.tab;
      document.querySelectorAll('.tab').forEach(el => el.classList.toggle('active', el === tab));
      if (state.detail) renderDetail(state.detail);
    }));
    document.addEventListener('keydown', e => {
      if (e.altKey || e.ctrlKey || e.metaKey ||
          ['INPUT','TEXTAREA','SELECT'].includes(document.activeElement?.tagName)) return;
      if (e.key === 'ArrowLeft') { e.preventDefault(); move(-1); }
      if (e.key === 'ArrowRight') { e.preventDefault(); move(1); }
    });
    await updateEpisodes();
  } catch(e) { message('回放器初始化失败：'+e.message, true); }
}
init();
