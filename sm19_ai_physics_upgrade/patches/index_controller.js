INDEX.HTML — ADD THE AI PHYSICS ENGINEER CONTROLLER

Find the existing line near the lower part of the main <script>:

$('#sm19run').addEventListener('click',async()=>{

Paste this JavaScript immediately ABOVE that line:

// SM19 OPENROUTER AI PHYSICS ENGINEER
async function loadPhysicsEngineerStatus(){
  const badge=$('#physics-ai-status');
  try{
    const r=await fetch('/api/sm19/physics-engineer/status');
    const d=await r.json();
    if(!r.ok)throw new Error(d.detail||'Status unavailable');
    badge.textContent=d.configured
      ? 'OpenRouter connected · '+d.planner_model+' · '+d.cost_tier+' tier'
      : 'OpenRouter key missing';
  }catch(err){
    badge.textContent='Physics engineer status error: '+err.message;
  }
}

async function runPhysicsEngineer(generateImplementation){
  const analyzeButton=$('#physics-ai-analyze');
  const buildButton=$('#physics-ai-build');
  const message=$('#physics-ai-message');
  const output=$('#physics-ai-result');
  const links=$('#physics-ai-links');
  analyzeButton.disabled=true;
  buildButton.disabled=true;
  links.replaceChildren();
  output.textContent='OpenRouter is auditing the current SM19 physics models...';
  message.textContent=generateImplementation
    ? 'Analyzing physical gaps, selecting equations, solving available formulas, and generating an additive code draft...'
    : 'Analyzing physical gaps, selecting equations, and solving available formulas...';

  try{
    const parameters=JSON.parse($('#physics-ai-parameters').value||'{}');
    if(!parameters||Array.isArray(parameters)||typeof parameters!=='object'){
      throw new Error('Physical parameters must be a JSON object.');
    }
    const r=await fetch('/api/sm19/physics-engineer',{
      method:'POST',
      headers:{'Content-Type':'application/json'},
      body:JSON.stringify({
        goal:$('#physics-ai-goal').value.trim(),
        parameters,
        generate_implementation:generateImplementation
      })
    });
    const d=await r.json();
    if(!r.ok)throw new Error(typeof d.detail==='string'?d.detail:JSON.stringify(d.detail||d));

    output.textContent=JSON.stringify(d,null,2);
    message.textContent='Physics engineering run completed · '+d.engine;

    const addLink=(label,url)=>{
      if(typeof url!=='string'||!url.startsWith('/api/generated/'))return;
      const a=document.createElement('a');
      a.href=url;
      a.target='_blank';
      a.rel='noopener noreferrer';
      a.textContent=label;
      a.style.color='#55f2ff';
      a.style.textDecoration='underline';
      links.appendChild(a);
    };
    if(d.implementation_draft){
      addLink('Open generated Python implementation draft',d.implementation_draft.url);
    }
    if(d.report_url){
      addLink('Open full engineering report',d.report_url);
    }
  }catch(err){
    message.textContent='Physics engineer error: '+err.message;
    output.textContent=err.stack||err.message;
  }finally{
    analyzeButton.disabled=false;
    buildButton.disabled=false;
  }
}

$('#physics-ai-analyze').addEventListener('click',()=>runPhysicsEngineer(false));
$('#physics-ai-build').addEventListener('click',()=>runPhysicsEngineer(true));
loadPhysicsEngineerStatus();
