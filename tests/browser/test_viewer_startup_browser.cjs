/* Full-course loading, on-demand compilation, and background refresh UX. */
const {chromium}=require('playwright');
const assert=require('node:assert/strict');
let browser;
(async()=>{
  const base=process.argv[2] || 'http://127.0.0.1:8893';
  const out=process.argv[3] || '/tmp/openl2-compiler-bench';
  const errors=[];
  browser=await chromium.launch({headless:true,...(process.env.CHROME_PATH?{executablePath:process.env.CHROME_PATH}:{})});
  const page=await browser.newPage({viewport:{width:1440,height:1000}});
  page.on('pageerror',error=>errors.push(error.message));
  await page.goto(base);
  await page.waitForFunction(()=>document.querySelector('#course-meta').textContent.includes('175 tasks'),null,{timeout:90000});
  console.log('Full English course rendered');
  const pending=await page.locator('#viewer-build-state').isVisible();
  if(pending)assert.match(await page.locator('#viewer-build-state').innerText(),/incomplete|Building|Running/i);
  await page.screenshot({path:out+'/full-course-view.png'});
  await page.locator('#open-sentence-explorer').click();
  assert.equal(await page.locator('#open-sentence-explorer').innerText(), 'Analyze');
  assert.equal(await page.locator('#sx-text').evaluate(e=>e.tagName), 'INPUT');
  await page.waitForFunction(()=>document.querySelector('#sx-analyze')?.disabled===false && !document.querySelector('#sx-results').hidden,null,{timeout:90000});
  const response=await page.request.get(base+'/api/explorer/config?level=a1');
  const config=await response.json();
  await page.locator('#sx-text').fill('Two tickets, please.');
  await page.locator('#sx-checkpoint').selectOption('');
  await page.locator('#sx-advanced > summary').click();
  await page.locator('#sx-analyzer').selectOption('exact');
  async function analyze(){const pending=page.waitForResponse(r=>r.url().endsWith('/api/explorer/analyze')&&r.request().method()==='POST',{timeout:90000});await page.locator('#sx-analyze').click();const r=await pending;assert.equal(r.status(),200);const data=await r.json();await page.waitForFunction(()=>document.querySelector('#sx-analyze').disabled===false);return data;}
  const cold=await analyze();
  const submitted=page.waitForResponse(r=>r.url().endsWith('/api/explorer/analyze')&&r.request().method()==='POST');
  await page.locator('#sx-text').press('Enter');
  assert.equal((await submitted).status(),200);
  await page.waitForFunction(()=>!document.querySelector('#sx-analyze').disabled);
  const warm=await analyze();
  assert.deepEqual(warm.proposals,cold.proposals);
  assert.ok(warm.proposals.valid_candidate_count>0);
  assert.equal(warm.review_status,'not_checked');
  await page.locator('#sx-checkpoint').selectOption(JSON.stringify(config.checkpoints[0].address));
  const before=await analyze();
  assert.equal(before.proposals.valid_candidate_count,0);
  assert.match(await page.locator('#sx-problems').innerText(),/hasn’t been introduced|prerequisite/i);
  await page.locator('#sx-checkpoint').selectOption(JSON.stringify(config.checkpoints.at(-1).address));
  const after=await analyze();
  assert.ok(after.proposals.valid_candidate_count>0);
  assert.equal(after.review_status,'not_checked');
  await page.locator('#sx-advanced > summary').click();
  await page.screenshot({path:out+'/full-course-explorer.png'});
  await page.locator('#sx-text').fill('Unsent preview stays here');
  await page.waitForFunction(()=>snapshot.validation_pending===false,null,{timeout:120000});
  assert.equal(await page.locator('#sx-text').inputValue(),'Unsent preview stays here');
  assert.equal(await page.locator('#sx-results').isVisible(),false);
  await page.setViewportSize({width:375,height:900});
  await page.screenshot({path:out+'/full-course-mobile.png'});
  assert.ok(await page.locator('#sentence-explorer').evaluate(e=>e.scrollWidth<=e.clientWidth));
  const labels=await page.evaluate(()=>{
    const original=snapshot;
    replaceSnapshot({...original,validation_pending:true,issues:[]});
    const checking=readinessSummary().label;
    const evidence=renderAnnotationEvidence({annotation_evidence:[{text:'Pending proof',validation_pending:true,
      validation_issues:[],linguistic_analysis:{source:'saved'},review_status:'not_loaded',unchecked:[]}]});
    replaceSnapshot(original);
    return {checking,evidence};
  });
  assert.equal(labels.checking,'Checking');
  assert.match(labels.evidence,/Not checked/);
  assert.doesNotMatch(labels.evidence,/>valid</);
  const idleDelay=await page.evaluate(()=>{
    const original=window.setTimeout;
    let delay;
    window.setTimeout=(_callback,milliseconds)=>{delay=milliseconds;return null;};
    try {scheduleViewerPoll({state:'ready',watch:true});}
    finally {window.setTimeout=original;}
    return delay;
  });
  assert.equal(idleDelay,15000,'Ready watched viewers should use a slower interval');
  // Exercise the actual asynchronous snapshot replacement path, including
  // both newly discovered issues and issues resolved by a source edit.
  const state=await page.evaluate(()=>({revision:viewerRevision,source:viewerSourceRevision,snapshot}));
  const issue={id:'review-regression',level:'a1',severity:'WARN',rule:'review_regression',
    location:'review-probe',message:'review-probe',stale:false,details:{}};
  await page.evaluate(()=>issuesFor('a1','review-probe'));
  for(const [index,issues] of [[1,[issue]],[2,[]]]){
    await page.route('**/api/viewer/status',route=>route.fulfill({json:{state:'ready',snapshot_available:true,
      revision:state.revision+index,source_revision:state.source,watch:false}}));
    await page.route('**/snapshot.json',route=>route.fulfill({json:{...state.snapshot,issues}}));
    await page.evaluate(()=>pollViewerStatus());
    assert.equal(await page.evaluate(()=>issuesFor('a1','review-probe').length),issues.length);
    await page.unroute('**/api/viewer/status');
    await page.unroute('**/snapshot.json');
  }
  let statusRequests=0;
  page.on('request',request=>{if(request.url().endsWith('/api/viewer/status'))statusRequests++;});
  await page.waitForTimeout(2200);
  assert.equal(statusRequests,0,'Completed no-watch servers should not be polled');
  const failed=await browser.newPage();
  let failedRequests=0;
  await failed.route('**/api/viewer/status',route=>{
    failedRequests++;
    return route.fulfill({json:{state:'error',watch:false,snapshot_available:false,error:'Invalid provider'}});
  });
  await failed.goto(base);
  await failed.waitForFunction(()=>document.querySelector('#view-title').textContent==='Course could not be built');
  await failed.waitForTimeout(1200);
  assert.equal(failedRequests,1,'Failed no-watch builds should not be polled');
  await failed.close();
  assert.deepEqual(errors,[]);
  console.log(JSON.stringify({fullCourse:true,readinessVisible:true,onDemandCompiler:true,cachedMatchingEquivalent:true,checkpointClosure:true,noAutoReview:true,editingSurvivesRefresh:true,mobile:true,enterSubmits:true,pendingLabels:true,issueRefresh:true,idlePollingStops:true,pageErrors:errors}));
  await browser.close();
})().catch(async error=>{console.error(error);await browser?.close();process.exitCode=1});
