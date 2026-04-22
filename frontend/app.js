/* CineGraph — Shared API Client & Utilities */
const CG = {
    async ask(q) {
        const r = await fetch('/ask', { method:'POST', headers:{'Content-Type':'application/json'}, body:JSON.stringify({question:q}) });
        if (!r.ok) { const e = await r.json().catch(()=>({})); throw new Error(e.detail||'API error '+r.status); }
        return r.json();
    },
    async health() { try { const r = await fetch('/health'); const d = await r.json(); return d.status==='ok'; } catch { return false; } },
    async evaluate() { const r = await fetch('/evaluate'); if (!r.ok) throw new Error('Evaluation failed'); return r.json(); },
    save(q, res) {
        const h = this.history(); h.unshift({id:Date.now(), question:q, response:res, time:new Date().toISOString()});
        if (h.length>100) h.length=100; localStorage.setItem('cg_hist', JSON.stringify(h));
    },
    history() { try { return JSON.parse(localStorage.getItem('cg_hist')||'[]'); } catch { return []; } },
    clearHistory() { localStorage.removeItem('cg_hist'); },
    setLast(r) { sessionStorage.setItem('cg_last', JSON.stringify(r)); },
    getLast() { try { return JSON.parse(sessionStorage.getItem('cg_last')); } catch { return null; } },
    pct(c) { return (c*100).toFixed(1)+'%'; },
    esc(s) { const d=document.createElement('div'); d.textContent=s; return d.innerHTML; },
    ago(iso) {
        const d=Date.now()-new Date(iso).getTime();
        if(d<60000)return 'Just now'; if(d<3600000)return Math.floor(d/60000)+'m ago';
        if(d<86400000)return Math.floor(d/3600000)+'h ago';
        return new Date(iso).toLocaleDateString('en-US',{month:'short',day:'numeric'});
    }
};
