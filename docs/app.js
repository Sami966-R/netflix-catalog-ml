const $=id=>document.getElementById(id), rows=db.rows;
const labels=['Similar titles','Movie or TV','Age ratings','Clusters','Forecasts','Catalog'];
const unique=a=>[...new Set(a)].sort();
const countries=unique(rows.flatMap(r=>r[3].split(', '))), genres=unique(rows.flatMap(r=>r[5].split(', ')));
const esc=v=>String(v).replaceAll('&','&amp;').replaceAll('<','&lt;').replaceAll('>','&gt;');
const options=(a,d)=>a.map(v=>'<option '+(v===d?'selected':'')+'>'+esc(v)+'</option>').join('');
const select=(id,label,a,d)=>'<label>'+label+'<select id="'+id+'">'+options(a,d)+'</select></label>';
const input=(id,label,placeholder)=>'<label>'+label+'<input id="'+id+'" placeholder="'+placeholder+'"></label>';
const table=(headers,items)=>'<div class="scroll"><table><thead><tr>'+headers.map(h=>'<th>'+h+'</th>').join('')+'</tr></thead><tbody>'+items.map(row=>'<tr>'+row.map(v=>'<td>'+esc(v)+'</td>').join('')+'</tr>').join('')+'</tbody></table></div>';
let page=0;
function setup(n){
 page=n;
 document.querySelectorAll('#tabs button').forEach((b,i)=>b.setAttribute('aria-pressed',i===n));
 $('benchmark').hidden=n!==1;$('annual').hidden=n!==5;
 $('title').textContent=['Find a similar title','Movie or TV show?','Explore maturity ratings','Explore five clusters','Test a forecast','Browse the catalog'][n];
 $('intro').textContent=[
 'Search 8,787 titles. Pick a match to see its five nearest neighbors by TF-IDF cosine similarity.',
 'Try a new combination of metadata. Duration is excluded because its units reveal the answer.',
 'Estimate a maturity label from comparable titles. This experiment cannot assess suitability for children.',
 'Filter the saved K-means assignments. The groups overlap, with a sampled silhouette score of 0.245.',
 'Compare release-year counts in this snapshot with estimates made from data through 2017.',
 'Filter by title, country and format. Counts reflect the catalog snapshot through September 2021.'][n];
 const search=input('query','Title or ID','Try Money Heist or s1');
 $('fields').innerHTML=n===0?search+'<label>Select a title<select id="pick"></select></label>':
 n<=2?select('country','Country',countries,'United States')+select('genre','Genre',genres,'Dramas')+
 '<label>Release year<input type="number" id="year" min="1925" max="2021" value="2018" required></label>'+
 (n===2?select('kind','Format',['Movie','TV Show']):'')+'<button>Estimate</button>':
 n===4?select('method','Method',['ridge_trend','last_value','three_year_mean'])+select('period','Year',['All years','2018','2019','2020']):
 search+(n===3?select('group','Cluster',['0','1','2','3','4']):select('where','Country',['All countries',...countries]))+select('format','Format',['All formats','Movie','TV Show']);
 $('fields').oninput=e=>{if(e.target.id==='query')offset=0;if(n<=2&&n>0){$('out').textContent='Select Estimate to refresh.';return}update(e.target.id)};
 $('fields').onsubmit=e=>{e.preventDefault();update()};
 offset=0;update();
}
let offset=0;
const titleMatch=(r,q)=>r[0]===q||r[1].toLowerCase().includes(q);
function update(field){
 const val=id=>$(id).value;
 const q=$('query')?val('query').trim().toLowerCase():'';
 let result='';
 if(page===0){
  if(field!=='pick'){
   const ids=rows.map((r,i)=>i).filter(i=>titleMatch(rows[i],q)).sort((a,b)=>Number(rows[b][0]===q)-Number(rows[a][0]===q));
   $('pick').innerHTML=ids.slice(0,100).map(i=>'<option value="'+i+'">'+esc(rows[i][1])+' · '+rows[i][0]+'</option>').join('');
  }
  if(!val('pick'))result='No matches. Try another title.';
  else{
   const i=+val('pick'), r=rows[i];
   result='<strong>'+esc(r[1])+'</strong><p>'+esc([r[2],r[4],r[5]].join(' · '))+'</p>'+table(['Title','Year','Similarity'],db.neighbors[i].map(([j,s])=>[rows[j][1],rows[j][4],s.toFixed(3)]))+'<small>First 100 search matches shown. Similarity measures shared metadata.</small>';
  }
 }else if(page<=2){
  const key=page===1?2:6, pred=page===1?8:9;
  const pool=rows.filter(r=>!r[pred]&&(page===1||r[2]===val('kind')));
  const distance=r=>Math.abs(r[4]-Number(val('year')))/10+Number(!r[3].split(', ').includes(val('country')))+2*Number(!r[5].split(', ').includes(val('genre')));
  const closest=pool.map(r=>[distance(r),r]).sort((a,b)=>a[0]-b[0]).slice(0,25);
  const votes={};for(const [,r] of closest)votes[r[key]]=(votes[r[key]]||0)+1;
  const [winner,count]=Object.entries(votes).sort((a,b)=>b[1]-a[1])[0];
  result='<small>LIVE ESTIMATE · NEAREST NEIGHBORS</small><h2>'+esc(winner)+' · '+count+' of 25 votes</h2><p>Training rows only. A genre mismatch adds 2, a country mismatch adds 1 and each year adds 0.1 to distance. Ties use catalog order. Votes are not calibrated probabilities.</p>'+table(['Nearest titles','Year','Label'],closest.slice(0,4).map(([,r])=>[r[1],r[4],r[key]]))+
  '<h3>Saved random forest results</h3><p>'+(page===1?'89.36% accuracy · Macro F1 0.873':'47.61% accuracy · Macro F1 0.320 across 14 ratings')+'. These scores apply only to the saved model on the random test split.</p>'+input('saved','Search test predictions','Enter a title or ID')+'<div id="preds"></div>';
 }else if(page===4){
  const f=db.forecasts.filter(r=>r[3]===val('method')&&(val('period')==='All years'||r[0]==val('period')));
  result='<h2>Mean absolute error · '+(f.reduce((a,r)=>a+Math.abs(r[1]-r[2]),0)/f.length).toFixed(2)+'</h2>'+table(['Year','Actual','Estimate','Absolute error'],f.map(r=>[r[0],r[1],r[2].toFixed(2),Math.abs(r[1]-r[2]).toFixed(2)]))+'<p>Ridge won rolling validation. Across 2018–2020, the simple last-value baseline had the lowest error.</p>';
 }else{
  if(field!=='paging')offset=0;
  const list=rows.filter(r=>titleMatch(r,q)&&(val('format')==='All formats'||val('format')===r[2])&&(page===3?r[7]==val('group'):val('where')==='All countries'||r[3].split(', ').includes(val('where'))));
  result='<strong>'+list.length.toLocaleString('en-US')+' matches</strong> · '+list.filter(r=>r[2]==='Movie').length+' movies'+(list.length?table(['Title','Year','Country','Rating'],list.slice(offset,offset+12).map(r=>[r[1],r[4],r[3],r[6]]))+
  '<button id="back" '+(!offset?'disabled':'')+'>Previous</button> '+(offset+1)+'–'+Math.min(offset+12,list.length)+' <button id="next" '+(offset+12>=list.length?'disabled':'')+'>Next</button>':'');
 }
 $('out').innerHTML=result;
 if($('next'))for(const [id,step] of [['next',12],['back',-12]])$(id).onclick=()=>{offset+=step;update('paging')};
 if($('saved')){
  const k=page===1?8:9;
  $('saved').oninput=()=>{
   const matches=rows.filter(r=>r[k]&&titleMatch(r,val('saved').trim().toLowerCase()));
   $('preds').innerHTML=matches.length?'Showing '+Math.min(8,matches.length)+' of '+matches.length+table(['Title','Actual','Predicted'],matches.slice(0,8).map(r=>[r[1],r[k===8?2:6],r[k]])):'No matching test titles.';
  };$('saved').oninput();
 }
}
$('tabs').innerHTML=labels.map((x,i)=>'<button onclick="setup('+i+')">'+x+'</button>').join('');
setup(0);
