import { useState, useEffect, useRef } from "react";
import { ResponsiveContainer, AreaChart, CartesianGrid, XAxis, YAxis, Tooltip, Area } from "recharts";
import "./style.css";

const sample = "To be, or not to be, that is the question.\nTo sleep, perchance to dream.";
const radioStories = "At midnight, the radio came on. A voice said my name. It was my father. We had buried him three years ago. At midnight, the radio came on. Someone whispered my name. Then the radio asked me to check under the bed. ";
export default function App() {
    const [text, setText] = useState(sample);
    const [epochs, setEpochs] = useState(10);
    const [learningRate, setLearningRate] = useState(0.01);
    const [losses, setLosses] = useState([]);
    const [prompt, setPrompt] = useState("");
    const [length, setLength] = useState(100);
    const [chats, setChats] = useState([]);
    const [typing, setTyping] = useState(null);
    const [visible, setVisible] = useState("");
    useEffect(() => {
        if (!typing) return;
        const letters = Array.from(typing.answer);
        let count = 0;
        const timer = setInterval(() => {
            count += Math.max(1, Math.ceil(letters.length / 600));
            if (count >= letters.length) {
                clearInterval(timer);
                setTyping(null);
            } else {
                setVisible(letters.slice(0, count).join(""));
            }
        }, 40);
        return () => clearInterval(timer);
    }, [typing]);
    const [current, setCurrent] = useState(null);
    const [panel, setPanel] = useState("");
    const [sidebar, setSidebar] = useState(false);
    const dialog = useRef(null);
    const end = useRef(null);
    useEffect(() => {
        const box = end.current?.parentElement;
        if (box && box.scrollHeight - box.scrollTop - box.clientHeight < 80)
            box.scrollTop = box.scrollHeight;
    }, [visible, typing]);
    const turns = chats.find(chat => chat.id === current)?.turns ?? [];
    useEffect(() => { end.current?.scrollIntoView(); }, [current, chats]);
    const [history, setHistory] = useState([]);
    const [busy, setBusy] = useState("");
    const [error, setError] = useState("");
    const [trainedText, setTrainedText] = useState("");
    const [historyError, setHistoryError] = useState(false);

    useEffect(() => { fetchHistory(); }, []);

    async function handleTrain(e) {
        e.preventDefault();
        if (text.length < 2) return setError("Enter at least two training characters.");
        setBusy("train");
        setError("");
        try {
            const response = await fetch("/api/train", {
                method: "POST", headers: {"Content-Type": "application/json"},
                body: JSON.stringify({text, epochs, learningRate})
            });
            if (!response.ok) throw new Error();
            const data = await response.json();
            if (!data.every(Number.isFinite)) throw new Error();
            setLosses(data);
            setTrainedText(text);
            if (!prompt) setPrompt(text.trim().split(/\s+/).slice(0,2).join(" "));
            await fetchHistory();
        } catch {
            setError("Training failed. Check the server and try a smaller learning rate.");
        } finally { setBusy(""); }
    }

    async function handleGenerate(e) {
        e.preventDefault();
        if (trainedText && [...prompt].some(c => !trainedText.includes(c)))
            return setError("Use only characters found in the trained text, including capitalization.");
        setBusy("generate");
        setError("");
        try {
            const response = await fetch("/api/generate", {
                method: "POST", headers: {"Content-Type": "application/json"},
                body: JSON.stringify({prompt, length})
            });
            if (!response.ok) throw new Error();
            const result = await response.text();
            if (result === "Please train a model first.") return openPanel("train");
            if (!result.startsWith(prompt)) throw new Error();
            const id = current ?? Date.now();
            const turn = { prompt, answer: result.slice(prompt.length) };
            setVisible("");
            setTyping(window.matchMedia("(prefers-reduced-motion: reduce)").matches ? null : turn);
            setChats([{id, turns: [...turns, turn]}, ...chats.filter(chat => chat.id !== id)]);
            setCurrent(id);
            setPrompt("");
        } catch { setError("Generation failed. Check your prompt and try again."); }
        finally { setBusy(""); }
    }

    async function fetchHistory() {
        try {
            const response = await fetch("/api/history");
            if (!response.ok) throw new Error();
            setHistory(await response.json());
            setHistoryError(false);
        } catch { setHistoryError(true); }
    }

    function loadStoryExample() {
        setText(radioStories);
        setEpochs(800);
        setLearningRate(0.01);
        setPrompt("At midnight");
        setLength(95);
    }

    function openChat(id) {
        setTyping(null);
        setCurrent(id);
        setPrompt("");
        setError("");
        setSidebar(false);
    }

    function openPanel(name) {
        setPanel(name);
        setSidebar(false);
        setError("");
        if (name === "history") fetchHistory();
        dialog.current.showModal();
    }

    return <div className="workspace">
        <header>
            <button className="toggle" aria-label="Open chats" aria-expanded={sidebar} onClick={()=>setSidebar(true)}>
                <svg width="22" height="22" viewBox="0 0 24 24" fill="none" stroke="currentColor" strokeWidth="1.7">
                    <rect x="2" y="4" width="20" height="16" rx="3"/><path d="M9 4v16"/>
                </svg>
            </button>
            <button disabled={!!busy} onClick={()=>openChat(null)}>＋ New chat</button>
            <button onClick={()=>openPanel("train")}>Train model</button>
            <button onClick={()=>openPanel("history")}>History</button>
        </header>
        {sidebar && <button aria-label="Close sidebar" className="scrim" onClick={()=>setSidebar(false)}/>}
        <aside className={sidebar?"open":""}>
            <h1>Workspace</h1>
            <button disabled={!!busy} onClick={()=>openChat(null)}><i>＋</i>New chat</button>
            <button onClick={()=>openPanel("train")}><i>⚙</i>Train model</button>
            <button onClick={()=>openPanel("history")}><i>↺</i>Training history</button>
            {chats.length>0 && <small>Recent chats</small>}
            {chats.map(chat=><button key={chat.id} disabled={!!busy} className={current===chat.id?"selected":""}
                onClick={()=>openChat(chat.id)}>{chat.turns[0].prompt}</button>)}
            <footer>Character transformer<br/>32-character context</footer>
        </aside>
        <main className={turns.length?"conversation":"welcome"}>
            {turns.length===0 ? <h2>JGPT<span aria-hidden="true">_</span></h2> :
                <div className="messages" role="log">
                    {turns.map((turn,index)=><article key={index}>
                        <p className="user">{turn.prompt}</p>
                        <strong>JGPT</strong>
                        <p className={turn===typing ? "answer typing" : "answer"}
                           aria-label={turn.answer}>{turn===typing ? visible : turn.answer}</p>
                    </article>)}
                    <div ref={end}/>
                </div>}
            <div className="compose">
                {!trainedText && !turns.length && <button className="example" onClick={loadStoryExample}>Try “At midnight”</button>}
                <form onSubmit={handleGenerate}>
                    <textarea aria-label="Prompt" placeholder="Write a prompt…" rows={2} value={prompt}
                        disabled={!!busy} onChange={e=>setPrompt(e.target.value)}
                        onKeyDown={e=>{
                            if(e.key==="Enter" && !e.shiftKey && !e.nativeEvent.isComposing){
                                e.preventDefault();
                                if(prompt.trim() && !busy) e.currentTarget.form.requestSubmit();
                            }
                        }}/>
                    <div className="bar">
                        <button type="button" className="model" onClick={()=>openPanel("train")}>
                            {trainedText?"Trained model":"Train model"} ›
                        </button>
                        <label>Length <input aria-label="Characters to generate" type="number" min="1" required
                            value={length} onChange={e=>setLength(e.target.valueAsNumber || "")}/></label>
                        <button className="send" aria-label="Generate continuation" disabled={!!busy || !prompt.trim()}>↑</button>
                    </div>
                </form>
                {typing ? <p><button className="skip" onClick={()=>setTyping(null)}>Show full reply</button></p> :
                error && !panel ? <p role="alert">{error}</p> :
                <p aria-live="polite">{busy==="generate"?"Writing…":busy==="train"?"Training…":trainedText?
                    "Each prompt generates a new continuation.":text === radioStories ? "Send to try the active model. Use Train model to rebuild the example." : "Train on a passage to start generating text."}</p>}
            </div>
        </main>
        <dialog ref={dialog} onClose={()=>{setPanel("");setError("");}}>
            <button className="close" aria-label="Close" onClick={()=>dialog.current.close()}>×</button>
            {panel==="train" && <>
                <h2>Train model</h2>
                <button className="example" onClick={loadStoryExample}>Load two-story example · 800 epochs</button>
                <form id="train" onSubmit={handleTrain}>
                    <label>Training text <small>{text.length.toLocaleString()} characters</small>
                        <textarea rows={6} value={text} onChange={e=>{setText(e.target.value); if(text===radioStories) setEpochs(10);}} required minLength={2}/>
                    </label>
                    <div className="pair">
                        <label>Epochs<input type="number" min="1" required value={epochs} onChange={e=>setEpochs(e.target.valueAsNumber || "")}/></label>
                        <label>Learning rate<input type="number" min="0.000001" step="any" required value={learningRate} onChange={e=>setLearningRate(e.target.valueAsNumber || "")}/></label>
                    </div>
                    <p>Each run starts fresh and replaces the current model.</p>
                    <button className="primary" disabled={!!busy}>{busy==="train"?"Training…":"Train model"}</button>
                </form>
                {error && <p role="alert">{error}</p>}
                {losses.length>0 && <>
                    <h3>Latest loss · {losses.at(-1).toFixed(4)}</h3>
                    <LossChart losses={losses}/>
                    <button className="primary" onClick={()=>dialog.current.close()}>Back to chat</button>
                </>}
            </>}
            {panel==="history" && <>
                <h2>Training history</h2>
                {historyError?<button onClick={fetchHistory}>Retry loading history</button>:
                !history.length?<p>No training runs yet.</p>:
                <div className="scroll"><table>
                    <thead><tr><th>Run</th><th>Characters</th><th>Epochs</th><th>Rate</th><th>Loss</th><th>Date</th></tr></thead>
                    <tbody>{history.map(run=><tr key={run.id}>
                        <td>#{run.id}</td><td>{run.characterCount.toLocaleString()}</td><td>{run.epochs}</td>
                        <td>{run.learningRate}</td><td>{run.finalLoss.toFixed(4)}</td><td>{new Date(run.createdAt).toLocaleString()}</td>
                    </tr>)}</tbody>
                </table></div>}
            </>}
        </dialog>
    </div>;
}

function LossChart({losses}) {
    const data=losses.map((loss,i)=>({epoch:i+1,loss}));
    return <div className="chart">
        <ResponsiveContainer width="100%" height={205}>
            <AreaChart data={data} margin={{top:14,right:14,bottom:0,left:0}}>
                <defs><linearGradient id="shade" x1="0" y1="0" x2="0" y2="1">
                    <stop stopColor="#427aff" stopOpacity=".4"/><stop offset="100%" stopColor="#427aff" stopOpacity=".02"/>
                </linearGradient></defs>
                <CartesianGrid vertical={false} stroke="#d6dfef" strokeDasharray="4 4"/>
                <XAxis dataKey="epoch" axisLine={false} tickLine={false} tickMargin={9}/>
                <YAxis domain={["auto","auto"]} width={48} tickFormatter={n=>Number(n.toPrecision(3))} axisLine={false} tickLine={false}/>
                <Tooltip labelFormatter={n=>"Epoch "+n} contentStyle={{background:"#ffffff",border:"1px solid #d6dfef",borderRadius:8}}/>
                <Area dataKey="loss" type="linear" stroke="#2054e5" strokeWidth={2.5} fill="url(#shade)" dot={data.length<26?{r:3,fill:"#ffffff"}:false} isAnimationActive={false}/>
            </AreaChart>
        </ResponsiveContainer>
        Epoch
    </div>;
}
