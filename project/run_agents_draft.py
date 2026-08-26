"""run_submit.py - Munder Difflin Multi-Agent System"""
import os, dotenv
dotenv.load_dotenv(".env")
os.environ["OPENAI_API_KEY"]  = os.environ.get("UDACITY_OPENAI_API_KEY") or os.environ.get("OPENAI_API_KEY","")
os.environ["OPENAI_BASE_URL"] = "https://openai.vocareum.com/v1"
from project_solution import db_engine, init_database, create_transaction, get_all_inventory, generate_financial_report, search_quote_history
import pandas as pd, time, re, json
from datetime import datetime
from pydantic_ai import Agent

PRICE_MAP = {"glossy":0.15,"cardstock":0.25,"cover":0.25,"colored":0.09,"poster":0.12,
    "photo":0.25,"kraft":0.08,"banner":0.08,"butcher":0.04,"crepe":0.06,
    "patterned":0.12,"invitation":0.15,"presentation":0.20,"a4":0.05,"text":0.05}
CATALOG = [
    ("cover stock","100 lb cover stock"),("text paper","80 lb text paper"),
    ("photo paper","Photo paper"),("poster paper","Large poster paper (24x36 inches)"),
    ("banner paper","Banner paper"),("crepe paper","Crepe paper"),
    ("butcher paper","Butcher paper"),("kraft paper","Kraft paper"),
    ("colored paper","Colored paper"),("coloured paper","Colored paper"),
    ("patterned paper","Patterned paper"),("invitation card","Invitation cards"),
    ("presentation folder","Presentation folders"),("card stock","Cardstock"),
    ("cardstock","Cardstock"),("glossy paper","Glossy paper"),
    ("printer paper","A4 paper"),("printing paper","A4 paper"),
    ("copy paper","A4 paper"),("white paper","A4 paper"),
    ("standard paper","A4 paper"),("a4 paper","A4 paper"),
    ("a4","A4 paper"),("glossy","Glossy paper"),("colorful","Colored paper"),
    ("coloured","Colored paper"),("colored","Colored paper"),
    ("kraft","Kraft paper"),("poster","Large poster paper (24x36 inches)"),
    ("banner","Banner paper"),("butcher","Butcher paper"),
    ("crepe","Crepe paper"),("patterned","Patterned paper"),
    ("invitation","Invitation cards"),("folder","Presentation folders"),
]
NOT_CAT = ["balloon","balloons","streamer","streamers","confetti",
    "napkin","napkins","flyer","flyers","ticket","tickets",
    "a3 paper","a3 sheet","a3 glossy","a5 paper",
    "construction paper","tracing paper","tissue paper","matte paper"]

def to_db(s):
    try: return datetime.strptime(s,"%m/%d/%y").strftime("%Y-%m-%d")
    except: return s
def price(n):
    low=n.lower()
    for k,p in PRICE_MAP.items():
        if k in low: return p
    return 0.10
def disc(q): return 0.15 if q>=5000 else 0.10 if q>=1000 else 0.05 if q>=500 else 0.0
def nq(text,pos):
    w=text[max(0,pos-70):pos+40]
    hits=[(abs(m.start()-(pos-max(0,pos-70))),int(m.group().replace(',','')))
          for m in re.finditer(r'\b(\d[\d,]*)\b',w)]
    return sorted(hits)[0][1] if hits else 100
def get_items(req):
    t=req.lower(); items=[]; seen=set()
    for kw in NOT_CAT:
        if kw in t: items.append({"item":kw,"qty":nq(t,t.find(kw)),"ok":False})
    for kw,iv in CATALOG:
        if kw in t and iv not in seen:
            items.append({"item":iv,"qty":nq(t,t.find(kw)),"ok":True}); seen.add(iv)
    return items
def chk(items,inv):
    av,rj=[],[]
    for it in items:
        if not it["ok"]: rj.append(f"NOT_IN_CATALOG|{it['item']}"); continue
        n,q=it["item"],it["qty"]; s=int(inv.get(n,0))
        if s>=q: av.append({"item":n,"qty":q,"stock":s})
        elif s>0: av.append({"item":n,"qty":s,"orig":q,"stock":s})
        else: rj.append(f"OUT_OF_STOCK|{n}")
    return av,rj
def mk_rpt(av,rj):
    L=[f"AVAILABLE|{a['item']}|FILL:{a['qty']}of{a.get('orig',a['qty'])}|STOCK:{a['stock']}" for a in av]
    L+=rj; return "\n".join(L) or "No items."

inv_agent   = Agent('openai:gpt-4o-mini', system_prompt="Inventory Analyst, Munder Difflin. Summarize the availability report in 2 sentences.")
quote_agent = Agent('openai:gpt-4o-mini', system_prompt="Pricing Specialist, Munder Difflin. DISCOUNTS:<500=0%|500-999=5%|1000-4999=10%|5000+=15%. Quote AVAILABLE items. Format:Item|Qty|Unit$|Disc%|Net$|LineTotal. End:GRAND TOTAL:$X.XX")
resp_agent  = Agent('openai:gpt-4o-mini', system_prompt="Operations Manager, Munder Difflin. Write professional order confirmation. First line: STATUS given. List items. End:TOTAL ORDER AMOUNT:$X.XX")

@quote_agent.tool_plain
def get_historical_quotes(t:str)->str:
    h=search_quote_history([x.strip() for x in t.split(",") if x.strip()],limit=3)
    return "None." if not h else json.dumps(h,indent=2,default=str)

def fallback_resp(status,av,rj,total):
    lines=[f"STATUS: {status}","","Order Summary:"]
    for a in av: lines.append(f"  [OK] {a['item']} x{a['qty']} @ ${price(a['item'])*(1-disc(a['qty'])):.3f} each")
    for r in rj: lines.append(f"  [X]  {r.split('|')[1] if '|' in r else r}")
    lines.append(f"\nTOTAL ORDER AMOUNT: ${total:.2f}")
    return "\n".join(lines)

def process(req, rdate=None):
    if not rdate: rdate=datetime.now().strftime("%m/%d/%y")
    db=to_db(rdate); inv=get_all_inventory(db)
    items=get_items(req); av,rj=chk(items,inv)
    rpt=mk_rpt(av,rj)
    status="REJECTED" if not av else "PARTIAL" if rj else "FULFILLED"
    total=sum(a["qty"]*price(a["item"])*(1-disc(a["qty"])) for a in av)
    # Record transactions (Python — always works)
    txns=[]
    for a in av:
        try: txns.append(f"TXN-{create_transaction(a['item'],'sales',a['qty'],round(a['qty']*price(a['item'])*(1-disc(a['qty'])),2),db)}")
        except: pass
    txn=",".join(txns) if txns else "none"
    # Try agents; fall back to Python response if API fails
    try:
        summary = inv_agent.run_sync(f"Report:\n{rpt}").output
        quote   = quote_agent.run_sync(f"Availability:\n{rpt}\nDate:{rdate}\nEnd:GRAND TOTAL:$X.XX").output if av else "No items."
        resp    = resp_agent.run_sync(f"STATUS:{status}\nRequest:'{req[:200]}'\nSummary:{summary}\nQuote:\n{quote}\nTxns:{txn}\nStart with:STATUS:{status}").output
        if f"STATUS:{status}" not in resp.upper() and f"STATUS: {status}" not in resp.upper():
            resp=f"STATUS: {status}\n\n{resp}"
    except Exception as e:
        resp=fallback_resp(status,av,rj,total)
        print(f"  [API fallback used: {type(e).__name__}]")
    return resp


orchestrator_agent = Agent('openai:gpt-4o-mini', system_prompt=(
    "You are the Sales Orchestrator for Munder Difflin Paper Co. "
    "For each customer order, plan the inventory check, pricing, and sales steps. "
    "Specify which items need verification, quoting, and finalization."))

def process_request_with_orchestrator(request: str, request_date: str = None) -> str:
    if not request_date: request_date = datetime.now().strftime("%m/%d/%y")
    db_date = to_db(request_date)
    # Orchestrator creates workflow plan
    plan = orchestrator_agent.run_sync(
        f"Create a workflow plan for this paper supply order:\n{request}").output
    # Python: safe inventory and status logic
    inventory = get_all_inventory(db_date)
    items = get_items(request)
    available, rejected = chk(items, inventory)
    report = mk_rpt(available, rejected)
    status = "REJECTED" if not available else "PARTIAL" if rejected else "FULFILLED"
    # Worker agents: inventory summary, quote, response
    inv_summary = inv_agent.run_sync(
        f"Orchestrator plan: {plan}\nAvailability:\n{report}\nSummarize briefly.").output
    quote = quote_agent.run_sync(
        f"Quote available items only:\n{report}\nEnd: GRAND TOTAL: $X.XX").output if available else "No items to quote."
    # Python: record transactions deterministically
    txn_ids = []
    for a in available:
        total = round(a["qty"] * price(a["item"]) * (1 - disc(a["qty"])), 2)
        try:
            tid = create_transaction(a["item"], "sales", a["qty"], total, db_date)
            txn_ids.append(f"TXN-{tid}")
        except: pass
    # Response agent finalizes customer-facing message
    resp = resp_agent.run_sync(
        f"STATUS: {status}\nInventory summary: {inv_summary}\n"
        f"Quote:\n{quote}\nTransactions: {txn_ids}\nRejected items: {rejected}\n"
        f"Begin with: STATUS: {status}").output
    if f"STATUS: {status}" not in resp.upper() and f"STATUS:{status}" not in resp.upper():
        resp = f"STATUS: {status}\n\n{resp}"
    return resp

def main():
    print("="*65)
    print("  MUNDER DIFFLIN PAPER CO. — MULTI-AGENT SYSTEM TEST")
    print("="*65)
    init_database(db_engine)
    inv=get_all_inventory("2025-04-01")
    print(f"\n  DB:{len(inv)} items")
    df=pd.read_csv("quote_requests_sample.csv")
    print(f"  {len(df)} requests\n"+"-"*65)
    results=[]
    for idx,row in df.iterrows():
        print(f"\nReq {idx+1:02}/{len(df)}|{row['job']}|{row['event']}")
        print(f"  {str(row['request'])[:80]}...")
        resp=process_request_with_orchestrator(row["request"],row["request_date"])
        ru=resp.upper()
        st=("REJECTED" if "STATUS: REJECTED" in ru or "STATUS:REJECTED" in ru else
            "PARTIAL"  if "STATUS: PARTIAL"  in ru or "STATUS:PARTIAL"  in ru else "FULFILLED")
        print(f"  =>{st}")
        results.append({"job":row["job"],"need_size":row["need_size"],
            "event":row["event"],"request":row["request"],
            "request_date":row["request_date"],"status":st,"response":resp})
        time.sleep(0.3)
    print("\n"+"="*65)
    rdf=pd.DataFrame(results)
    rdf.to_csv("test_results.csv",index=False)
    print(f"test_results.csv saved\n")
    for s,c in rdf["status"].value_counts().items():
        print(f"  {s:<12}{c:>3}  {'|'*c}")
    r=generate_financial_report("2025-04-17")
    print(f"\n  Cash:${r['cash_balance']:>10,.2f}  Inv:${r['inventory_value']:>10,.2f}  Total:${r['total_assets']:>10,.2f}")
    print("="*65)

if __name__=="__main__":
    main()