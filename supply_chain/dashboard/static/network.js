async function api(path, options = {}) {
  const opts = { ...options };
  const headers = { ...(opts.headers || {}) };
  if (opts.body && !headers["Content-Type"]) {
    headers["Content-Type"] = "application/json";
  }
  opts.headers = headers;
  const res = await fetch(path, opts);
  let data = {};
  try {
    data = await res.json();
  } catch (_) {
    data = {};
  }
  if (!res.ok) {
    const detail = data.detail || data.message || res.statusText || "Request failed";
    throw new Error(typeof detail === "string" ? detail : JSON.stringify(detail));
  }
  return data;
}

function showFlash(el, message, ok) {
  if (!el) {
    window.alert(message);
    return;
  }
  el.textContent = message;
  el.className = "flash show " + (ok ? "ok" : "error");
}

function hideFlash(el) {
  if (!el) return;
  el.className = "flash";
  el.textContent = "";
}

function statusBadge(status) {
  return '<span class="badge ' + status + '">' + status + "</span>";
}

function orderRows(orders, options) {
  options = options || {};
  if (!orders || !orders.length) {
    return '<tr><td colspan="6" class="empty">No orders</td></tr>';
  }
  return orders
    .map(function (o) {
      var eta = o.eta_days == null ? "-" : o.eta_days;
      var action = options.actionsHtml ? options.actionsHtml(o) : "";
      return (
        "<tr>" +
        "<td>" + o.id + "</td>" +
        "<td>" + o.type + "</td>" +
        "<td>" + statusBadge(o.status) + "</td>" +
        "<td>" + o.qty + "</td>" +
        "<td>" + eta + "</td>" +
        "<td>" + action + "</td>" +
        "</tr>"
      );
    })
    .join("");
}

function eventList(events) {
  if (!events || !events.length) return '<li class="empty">No events yet</li>';
  return events
    .slice(0, 30)
    .map(function (e) {
      return '<li><span class="day">Day ' + e.day + "</span>" + e.message + "</li>";
    })
    .join("");
}

window.NetworkUI = {
  api: api,
  showFlash: showFlash,
  hideFlash: hideFlash,
  statusBadge: statusBadge,
  orderRows: orderRows,
  eventList: eventList,
};
