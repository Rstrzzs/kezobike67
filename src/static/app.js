/* Progressive interactions. Every form also has a normal server submission. */
(() => {
  "use strict";
  const signature = form => JSON.stringify([...new FormData(form)].map(([key,value]) =>
    [key,value instanceof File ? [value.name,value.size,value.lastModified] : value]));
  const stale = () => {
    const result = document.querySelector(".forecast-card.calculated");
    if (result) result.dataset.stale = "true";
  };
  const announce = message => {
    let toast = document.querySelector(".app-toast");
    if (!toast) { toast = document.createElement("div");toast.className="app-toast";toast.setAttribute("role","status");document.body.append(toast); }
    toast.textContent=message;
    clearTimeout(window.bikeToastTimer);
    window.bikeToastTimer=setTimeout(() => toast.remove(),3500);
  };
  document.addEventListener("input",event => { if (event.target.closest(".forecast-form")) stale(); });
  document.addEventListener("change",event => { if (event.target.closest(".forecast-form")) stale(); });
  document.addEventListener("submit", async event => {
    const form=event.target;
    if (form.matches(".example-form")) {
      const source=event.submitter && event.submitter.dataset.example;
      if (!source) return;
      event.preventDefault();
      const values=JSON.parse(source),target=document.querySelector(".forecast-form");
      if (!target) return;
      Object.entries(values).forEach(([name,value]) => { const field=target.elements.namedItem(name);if(field) field.value=value; });
      stale();
      document.querySelectorAll(".example-form button").forEach(button => button.setAttribute("aria-pressed",String(button===event.submitter)));
      announce("Пример заполнен. Нажмите «Рассчитать спрос».");
      return;
    }
    if (!form.matches(".forecast-form, .scenario-form, .standard-form") || form.method.toLowerCase()!=="post") return;
    const submitter=event.submitter;
    if (submitter && submitter.value==="download") return;
    event.preventDefault();
    if (form.dataset.busy==="true") return;
    const submitted=signature(form),data=new FormData(form);
    if (submitter && submitter.name) data.append(submitter.name,submitter.value);
    const body=form.enctype==="multipart/form-data" ? data : new URLSearchParams(data);
    const buttons=[...form.querySelectorAll("button")];
    const label=submitter && submitter.innerHTML;
    form.dataset.busy="true";form.setAttribute("aria-busy","true");
    buttons.forEach(button => button.disabled=true);
    if (submitter) submitter.innerHTML='<span class="loading-spinner" aria-hidden="true"></span>Рассчитываем…';
    document.querySelector(".network-error")?.remove();
    try {
      const action=form.getAttribute("action");
      const response=await fetch(action,{method:"POST",body,credentials:"same-origin"});
      const html=await response.text(),parsed=new DOMParser().parseFromString(html,"text/html");
      const incoming=parsed.querySelector(".app main");
      if (!incoming) throw new Error("Missing application response");
      const previous=document.querySelector(".app main"),changed=signature(form)!==submitted;
      const replacement=[...incoming.querySelectorAll('form[method="post"]')].find(item =>
        new URL(item.getAttribute("action"),location.href).pathname===new URL(action,location.href).pathname);
      // Move the existing form into the new view: inputs and selected File objects survive.
      if (replacement) replacement.replaceWith(form);
      previous.replaceWith(incoming);
      window.BikePulseTheme?.apply(document.documentElement.dataset.theme);
      if (changed) stale();
      const result=incoming.querySelector(".error, .calculated, .scenario-result");
      if (result) {
        result.setAttribute("tabindex","-1");
        result.focus({preventScroll:true});
        if (window.innerWidth<800 || result.classList.contains("error")) result.scrollIntoView({behavior:"auto",block:"center"});
      }
      announce(response.ok ? "Готово. Прогноз рассчитан." : "Проверьте параметры: есть ошибка во вводе.");
    } catch (_) {
      const alert=document.createElement("div");alert.className="error network-error";alert.setAttribute("role","alert");
      alert.textContent="Не удалось получить ответ. Проверьте соединение и повторите расчёт. Введённые параметры сохранены.";
      form.before(alert);announce("Ответ не получен. Параметры сохранены.");
    } finally {
      form.dataset.busy="false";form.removeAttribute("aria-busy");
      buttons.forEach(button => button.disabled=false);
      if (submitter) submitter.innerHTML=label;
    }
  });
})();
