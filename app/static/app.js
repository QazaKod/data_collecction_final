(() => {
  "use strict";

  const state = {
    meta: null,
    map: null,
    layerGroup: null,
    metroDrawn: false,
  };

  const fmtKzt = (v) =>
    v === null || v === undefined || Number.isNaN(Number(v))
      ? "—"
      : `${Math.round(Number(v)).toLocaleString("ru-RU")} ₸`;

  const escapeHtml = (str) =>
    String(str ?? "")
      .replace(/&/g, "&amp;")
      .replace(/</g, "&lt;")
      .replace(/>/g, "&gt;")
      .replace(/"/g, "&quot;");

  function setStatusPill(text, cls) {
    const el = document.getElementById("status-pill");
    el.textContent = text;
    el.className = `status-pill ${cls}`;
  }

  function initTabs() {
    const tabExp = document.getElementById("tab-explorer");
    const tabCalc = document.getElementById("tab-calculator");
    const panExp = document.getElementById("panel-explorer");
    const panCalc = document.getElementById("panel-calculator");

    const activate = (which) => {
      const isExp = which === "explorer";
      tabExp.classList.toggle("active", isExp);
      tabExp.setAttribute("aria-selected", String(isExp));
      tabCalc.classList.toggle("active", !isExp);
      tabCalc.setAttribute("aria-selected", String(!isExp));
      panExp.classList.toggle("active", isExp);
      panCalc.classList.toggle("active", !isExp);
      if (isExp && state.map) {
        setTimeout(() => state.map.invalidateSize(), 60);
      }
    };
    tabExp.addEventListener("click", () => activate("explorer"));
    tabCalc.addEventListener("click", () => activate("calculator"));
  }

  function initMapIfAvailable() {
    if (typeof L === "undefined") {
      document.getElementById("map").classList.add("hidden");
      document.getElementById("map-fallback").classList.remove("hidden");
      return;
    }
    if (state.map) return;
    state.map = L.map("map").setView([43.2389, 76.915], 12);
    L.tileLayer("https://{s}.tile.openstreetmap.org/{z}/{x}/{y}.png", {
      attribution: "&copy; OpenStreetMap contributors",
      maxZoom: 18,
    }).addTo(state.map);
    state.layerGroup = L.layerGroup().addTo(state.map);
  }

  function renderMap(data, maxDistKm) {
    initMapIfAvailable();
    if (!state.map || !state.layerGroup) return;

    state.layerGroup.clearLayers();
    const uni = data.target_university;

    // Draw Almaty Metro Line 1 & 12 stations (east-to-west ordered by API)
    if (uni.is_almaty && state.meta && state.meta.almaty_metro.length > 0) {
      const metroCoords = state.meta.almaty_metro.map((s) => [s.lat, s.lon]);
      L.polyline(metroCoords, { color: "#0f172a", weight: 4, opacity: 0.75 }).addTo(state.layerGroup);
      for (const s of state.meta.almaty_metro) {
        L.circleMarker([s.lat, s.lon], {
          radius: 4.5,
          color: "#ffffff",
          weight: 1.5,
          fillColor: "#0f172a",
          fillOpacity: 0.95,
        })
          .bindTooltip(`Метро: ${escapeHtml(s.station)} (${escapeHtml(s.station_en)})`)
          .addTo(state.layerGroup);
      }
    }

    // Target campus marker + search radius circle
    L.circle([uni.lat, uni.lon], {
      radius: maxDistKm * 1000,
      color: "#1d7a85",
      weight: 1.5,
      fillColor: "#1d7a85",
      fillOpacity: 0.06,
      dashArray: "6,4",
    }).addTo(state.layerGroup);

    L.circleMarker([uni.lat, uni.lon], {
      radius: 9,
      color: "#ffffff",
      weight: 2.5,
      fillColor: "#dc2626",
      fillOpacity: 1,
    })
      .bindPopup(`<strong>${escapeHtml(uni.short_name)}</strong><br/>${escapeHtml(uni.name)}<br/><em>${escapeHtml(uni.coord_source)}</em>`)
      .addTo(state.layerGroup);

    const boundsPts = [[uni.lat, uni.lon]];
    for (const item of data.items) {
      const color =
        item.valuation_label === "underpriced"
          ? "#10b981"
          : item.valuation_label === "overpriced"
          ? "#f59e0b"
          : "#2563eb";
      const isCentroid = item.coord_precision === "district_centroid";
      const costLine = data.include_winter_total
        ? `Зимой/чел: <strong>${fmtKzt(item.your_total_winter_kzt)}</strong>`
        : `Аренда/чел: <strong>${fmtKzt(item.your_rent_kzt)}</strong>`;
      L.circleMarker([item.lat, item.lon], {
        radius: 6.5,
        color: isCentroid ? "#334155" : "#ffffff",
        weight: isCentroid ? 2 : 1.5,
        dashArray: isCentroid ? "3,2" : null,
        fillColor: color,
        fillOpacity: isCentroid ? 0.65 : 0.9,
      })
        .bindPopup(
          `<strong>${escapeHtml(item.district)} · ${item.rooms}R / ${item.area_m2} м²</strong><br/>` +
            `Цена: ${fmtKzt(item.price_kzt)} | ${costLine}<br/>` +
            `ML OOF: ${fmtKzt(item.ml_fair_rent_kzt)} (${item.valuation_diff_pct > 0 ? "+" : ""}${item.valuation_diff_pct}%)<br/>` +
            `До ${escapeHtml(uni.short_name)}: ${item.dist_to_target_km} км` +
            (isCentroid ? "<br/><em>Центроид района (не точный GPS)</em>" : "")
        )
        .addTo(state.layerGroup);
      boundsPts.push([item.lat, item.lon]);
    }

    if (boundsPts.length > 1) {
      state.map.fitBounds(boundsPts, { padding: [28, 28], maxZoom: 14 });
    } else {
      state.map.setView([uni.lat, uni.lon], 13);
    }
    setTimeout(() => state.map.invalidateSize(), 60);
  }

  function renderTable(data) {
    const tbody = document.getElementById("rec-tbody");
    tbody.innerHTML = "";
    document.getElementById("rec-count-badge").textContent = `Показано ${data.items.length} из ${data.eligible_count}`;

    for (const item of data.items) {
      const valCls =
        item.valuation_label === "underpriced"
          ? "badge-under"
          : item.valuation_label === "overpriced"
          ? "badge-over"
          : "badge-fair";
      const valText =
        item.valuation_label === "underpriced"
          ? `Выгодно ${item.valuation_diff_pct}%`
          : item.valuation_label === "overpriced"
          ? `Выше ML +${item.valuation_diff_pct}%`
          : `В рынке (${item.valuation_diff_pct > 0 ? "+" : ""}${item.valuation_diff_pct}%)`;

      const osrmText =
        item.osrm_drive_nearest_uni_min !== null
          ? `OSRM до ${escapeHtml(item.nearest_uni_short)}: ${item.osrm_drive_nearest_uni_min.toFixed(1)} мин`
          : "OSRM: нет (центроид)";
      const metroText = item.nearest_metro
        ? `Метро: ${escapeHtml(item.nearest_metro)} (${item.dist_metro_km} км)`
        : "";
      const yourShare = data.include_winter_total
        ? `<strong>${fmtKzt(item.your_total_winter_kzt)}</strong><div class="sub-line">аренда ${fmtKzt(item.your_rent_kzt)}</div>`
        : `<strong>${fmtKzt(item.your_rent_kzt)}</strong><div class="sub-line">${item.your_total_winter_kzt !== null ? `зимой ${fmtKzt(item.your_total_winter_kzt)}` : "тариф Алматы н/д"}</div>`;

      const gpsBadge =
        item.coord_precision === "exact_gps"
          ? `<span class="badge badge-neutral">Exact GPS</span>`
          : `<span class="badge badge-warn">Центроид</span>`;

      const statusBadge =
        item.listing_status === "active"
          ? `<span class="badge badge-under">Активно</span>`
          : item.listing_status === "removed"
          ? `<span class="badge badge-removed">Снято</span>`
          : `<span class="badge badge-neutral">Не проверено</span>`;

      const tr = document.createElement("tr");
      tr.innerHTML = `
        <td>
          <a class="flat-link" href="${escapeHtml(item.url)}" target="_blank" rel="noopener noreferrer">${escapeHtml(item.district)}</a>
          <div class="sub-line">${escapeHtml(item.address_clean)}</div>
          <div class="sub-line">${escapeHtml(item.source)}</div>
        </td>
        <td>
          <strong>${item.rooms}R · ${item.area_m2} м²</strong>
          <div class="sub-line">${fmtKzt(item.price_per_m2)}/м²</div>
        </td>
        <td><strong>${fmtKzt(item.price_kzt)}</strong></td>
        <td>${yourShare}</td>
        <td>
          <strong>${fmtKzt(item.ml_fair_rent_kzt)}</strong>
          <div class="sub-line">[${fmtKzt(item.ml_q25_kzt)} – ${fmtKzt(item.ml_q75_kzt)}]</div>
        </td>
        <td>
          <strong>${item.dist_to_target_km.toFixed(2)} км</strong>
          <div class="sub-line">${osrmText}</div>
          ${metroText ? `<div class="sub-line">${metroText}</div>` : ""}
        </td>
        <td>
          ${statusBadge}
          <span class="badge ${valCls}">${valText}</span>
          ${gpsBadge}
          ${item.is_furnished ? `<span class="badge badge-neutral">Мебель</span>` : ""}
        </td>
      `;
      tbody.appendChild(tr);
    }
  }

  async function runRecommend(evt) {
    if (evt) evt.preventDefault();
    const btn = document.getElementById("rec-submit");
    const alertEl = document.getElementById("rec-alert");
    const emptyEl = document.getElementById("rec-empty");
    const kpiEl = document.getElementById("rec-kpis");
    const resWrap = document.getElementById("rec-results-wrap");

    alertEl.classList.add("hidden");
    emptyEl.classList.add("hidden");
    btn.disabled = true;
    const origText = btn.textContent;
    btn.textContent = "Поиск...";

    const payload = {
      university_short: document.getElementById("rec-uni").value,
      budget_per_person_kzt: Number(document.getElementById("rec-budget").value),
      roommates: Number(document.getElementById("rec-roommates").value),
      max_dist_km: Number(document.getElementById("rec-dist").value),
      sort_by: document.getElementById("rec-sort").value,
      include_winter_total: document.getElementById("rec-winter").checked,
      furnished_only: document.getElementById("rec-furnished").checked,
      exact_gps_only: document.getElementById("rec-exact-gps").checked,
      active_only: document.getElementById("rec-active-only").checked,
      limit: 25,
    };

    try {
      const res = await fetch("/api/recommend", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify(payload),
      });
      const data = await res.json();
      if (!res.ok) {
        const msg = Array.isArray(data.detail)
          ? data.detail.map((e) => e.msg).join("; ")
          : data.detail || "Ошибка сервера при поиске квартир.";
        throw new Error(msg);
      }

      kpiEl.classList.remove("hidden");
      document.getElementById("kpi-eligible").textContent = `${data.eligible_count} шт.`;
      document.getElementById("kpi-nearby").textContent = `из ${data.total_nearby_count} в радиусе ${payload.max_dist_km} км`;
      document.getElementById("kpi-share").textContent = `${data.affordable_share_pct.toFixed(1)}%`;
      document.getElementById("kpi-mode").textContent = `${data.roommates} чел · ${data.include_winter_total ? "зимой (АлТС+ONAY!)" : "базовая аренда"}`;
      document.getElementById("kpi-median").textContent = fmtKzt(data.median_your_cost_kzt);
      document.getElementById("kpi-cost-type").textContent = data.include_winter_total ? "с коммуналкой и проездом" : "только аренда";
      document.getElementById("kpi-campus").textContent = `${data.target_university.short_name} · ${data.target_university.city}`;
      document.getElementById("kpi-coord-src").textContent = data.target_university.coord_source;

      if (data.eligible_count === 0) {
        resWrap.classList.add("hidden");
        emptyEl.classList.remove("hidden");
        const winterHint = data.include_winter_total ? " (с учётом зимней коммуналки и ONAY!)" : "";
        document.getElementById("rec-empty-text").textContent =
          `0 из ${data.total_nearby_count} квартир рядом с ${data.target_university.short_name} укладываются в ${fmtKzt(data.budget_per_person_kzt)}/чел${winterHint}. ` +
          `Попробуйте увеличить число соседей (2–3 чел), расширить радиус или повысить бюджет.`;
      } else {
        resWrap.classList.remove("hidden");
        renderTable(data);
        renderMap(data, payload.max_dist_km);
      }
    } catch (err) {
      alertEl.textContent = err.message || "Не удалось связаться с API.";
      alertEl.classList.remove("hidden");
      kpiEl.classList.add("hidden");
      resWrap.classList.add("hidden");
    } finally {
      btn.disabled = false;
      btn.textContent = origText;
    }
  }

  async function runPredict(evt) {
    evt.preventDefault();
    const btn = document.getElementById("pred-submit");
    const alertEl = document.getElementById("pred-alert");
    const emptyEl = document.getElementById("pred-empty");
    const resEl = document.getElementById("pred-result");

    alertEl.classList.add("hidden");
    btn.disabled = true;
    const origText = btn.textContent;
    btn.textContent = "Расчёт...";

    const payload = {
      city: document.getElementById("pred-city").value,
      district: document.getElementById("pred-district").value,
      rooms: Number(document.getElementById("pred-rooms").value),
      area_m2: Number(document.getElementById("pred-area").value),
      dist_nearest_uni_km: Number(document.getElementById("pred-dist").value),
      floor: Number(document.getElementById("pred-floor").value),
      total_floors: Number(document.getElementById("pred-total-floors").value),
      roommates: Number(document.getElementById("pred-roommates").value),
      is_furnished: document.getElementById("pred-furnished").checked,
      has_internet: document.getElementById("pred-internet").checked,
      has_ac: document.getElementById("pred-ac").checked,
    };

    try {
      const res = await fetch("/api/predict", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify(payload),
      });
      const data = await res.json();
      if (!res.ok) {
        const msg = Array.isArray(data.detail)
          ? data.detail.map((e) => e.msg).join("; ")
          : data.detail || "Ошибка расчёта.";
        throw new Error(msg);
      }

      emptyEl.classList.add("hidden");
      resEl.classList.remove("hidden");
      document.getElementById("pred-fair").textContent = fmtKzt(data.predicted_fair_rent_kzt);
      document.getElementById("pred-band").textContent = `Диапазон [Q25–Q75]: ${fmtKzt(data.q25_rent_kzt)} — ${fmtKzt(data.q75_rent_kzt)}`;
      document.getElementById("pred-pp").textContent = fmtKzt(data.rent_per_person_kzt);

      const almRows = document.getElementById("pred-almaty-rows");
      if (data.is_almaty) {
        almRows.classList.remove("hidden");
        document.getElementById("pred-util").textContent = fmtKzt(data.est_utilities_winter_kzt);
        document.getElementById("pred-onay").textContent = fmtKzt(data.student_onay_pass_kzt);
        document.getElementById("pred-total-pp").textContent = fmtKzt(data.total_winter_per_person_kzt);
      } else {
        almRows.classList.add("hidden");
      }
      document.getElementById("pred-note").textContent = data.tariff_note;
    } catch (err) {
      alertEl.textContent = err.message || "Ошибка при обращении к /api/predict.";
      alertEl.classList.remove("hidden");
      resEl.classList.add("hidden");
    } finally {
      btn.disabled = false;
      btn.textContent = origText;
    }
  }

  async function bootstrap() {
    initTabs();

    const distSlider = document.getElementById("rec-dist");
    const distVal = document.getElementById("rec-dist-val");
    distSlider.addEventListener("input", () => {
      distVal.textContent = Number(distSlider.value).toFixed(1);
    });

    try {
      const [hRes, mRes] = await Promise.all([fetch("/api/health"), fetch("/api/meta")]);
      if (!hRes.ok || !mRes.ok) throw new Error("API health/meta check failed");
      const health = await hRes.json();
      const meta = await mRes.json();
      state.meta = meta;

      const maeText = health.heldout_test_mae_kzt
        ? `${(health.heldout_test_mae_kzt / 1000).toFixed(1)}k ₸`
        : `${(health.oof_mae_kzt / 1000).toFixed(1)}k ₸`;
      setStatusPill(
        `${health.clean_listings_count.toLocaleString("ru-RU")} квартир · 0% synthetic · Test MAE ${maeText}`,
        "status-ok"
      );

      // Populate universities grouped by Almaty vs Regional
      const uniSelect = document.getElementById("rec-uni");
      const gAlm = document.createElement("optgroup");
      gAlm.label = "Алматы и Каскелен (12 кампусов)";
      const gReg = document.createElement("optgroup");
      gReg.label = "Другие города Казахстана";
      for (const u of meta.universities) {
        const opt = document.createElement("option");
        opt.value = u.short_name;
        opt.textContent = `${u.short_name} — ${u.city}`;
        if (u.short_name === "KazNU") opt.selected = true;
        (u.is_almaty ? gAlm : gReg).appendChild(opt);
      }
      uniSelect.append(gAlm, gReg);

      // Populate stipend presets
      const presetsWrap = document.getElementById("stipend-presets");
      for (const p of meta.stipend_presets) {
        const b = document.createElement("button");
        b.type = "button";
        b.className = "preset-chip";
        b.title = p.source;
        b.textContent = p.label;
        b.addEventListener("click", () => {
          document.querySelectorAll(".preset-chip").forEach((c) => c.classList.remove("active"));
          b.classList.add("active");
          document.getElementById("rec-budget").value = p.amount_kzt;
          document.getElementById("rec-roommates").value = String(p.recommended_roommates);
          runRecommend();
        });
        presetsWrap.appendChild(b);
      }

      // Populate calculator city & Almaty district selects
      const citySel = document.getElementById("pred-city");
      for (const c of meta.cities) {
        const opt = document.createElement("option");
        opt.value = c;
        opt.textContent = c;
        if (c === "Алматы") opt.selected = true;
        citySel.appendChild(opt);
      }
      const distSel = document.getElementById("pred-district");
      for (const d of meta.almaty_districts) {
        const opt = document.createElement("option");
        opt.value = d;
        opt.textContent = d;
        if (d === "Бостандыкский") opt.selected = true;
        distSel.appendChild(opt);
      }
      const syncDistrictVisibility = () => {
        document
          .getElementById("pred-district-wrap")
          .classList.toggle("hidden", citySel.value !== "Алматы");
      };
      citySel.addEventListener("change", syncDistrictVisibility);
      syncDistrictVisibility();

      document.getElementById("recommend-form").addEventListener("submit", runRecommend);
      document.getElementById("predict-form").addEventListener("submit", runPredict);

      // Initial search
      await runRecommend();
    } catch (err) {
      setStatusPill("Ошибка подключения к API", "status-err");
      const alertEl = document.getElementById("rec-alert");
      alertEl.textContent = `Ошибка инициализации: ${err.message}`;
      alertEl.classList.remove("hidden");
    }
  }

  document.addEventListener("DOMContentLoaded", bootstrap);
})();
