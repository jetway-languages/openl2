/* Real full-English viewer: cumulative grammar and distinct authoring diagnostics. */
const {chromium}=require('playwright');
const assert=require('node:assert/strict');
const fs=require('node:fs');
let browser;
(async()=>{
  const base=process.argv[2] || 'http://127.0.0.1:8893';
  const output=process.argv[3] || '/tmp/openl2-cumulative-browser';
  fs.mkdirSync(output,{recursive:true});
  browser=await chromium.launch({headless:true,...(process.env.CHROME_PATH?{executablePath:process.env.CHROME_PATH}:{})});
  const page=await browser.newPage({viewport:{width:1440,height:1000}});
  const errors=[];
  page.on('pageerror',error=>errors.push(error.message));
  await page.goto(base+'/?tab=explorer&level=a2');
  async function ready(level){
    await page.waitForFunction(level=>[...(document.querySelector('#sx-checkpoint')?.options || [])].some(option=>option.textContent.startsWith(level+' ·')) && document.querySelector('#sx-analyze')?.disabled===false,level,{timeout:120000});
  }
  await ready('a2');
  async function run(text,checkpoint=''){
    await page.locator('#sx-text').fill(text);
    await page.locator('#sx-checkpoint').selectOption(checkpoint);
    const response=page.waitForResponse(r=>r.url().endsWith('/api/explorer/analyze') && r.request().method()==='POST' && r.request().postDataJSON().text===text,{timeout:120000});
    await page.locator('#sx-text').press('Enter');
    const result=await response;
    assert.equal(result.status(),200);
    const data=await result.json();
    await page.waitForFunction(()=>!document.querySelector('#sx-analyze').disabled);
    return data;
  }
  const store=await run('I am going to the store');
  assert.equal(store.proposals.valid_candidate_count,0);
  const mismatch=store.proposals.match_diagnostics.find(d=>d.code==='missing_provider_membership');
  assert.equal(mismatch.text,'store');
  assert.equal(mismatch.unassigned,true);
  assert.match(await page.locator('#sx-problems').innerText(),/store[\s\S]*known Concept[\s\S]*<Nominal>/);
  assert.match(await page.locator('#sx-problems').innerText(),/no level assignment in the inventory/);
  assert.doesNotMatch(await page.locator('#sx-problems').innerText(),/No complete match for “to”/);
  await page.screenshot({path:output+'/provider-membership.png'});
  const unknown=await run('I am going to the wug');
  assert.ok(unknown.proposals.match_diagnostics.some(d=>d.code==='unknown_concept' && d.text==='wug'));
  assert.match(await page.locator('#sx-problems').innerText(),/No Concept matches “wug”/);
  const park=await run('I am going to the park');
  assert.ok(park.proposals.valid_connected_candidate_count>0);
  for(const level of ['a1','a2','b1','b2','c1','c2']){
    const response=await page.request.post(base+'/api/explorer/analyze',{data:{level,text:park.text,analysis:park.analysis,analyzer:'exact'},timeout:120000});
    assert.equal(response.status(),200);
    const data=await response.json();
    assert.ok(data.proposals.valid_connected_candidate_count>0,'A1 grammar must remain available at '+level);
  }
  await page.locator('#level-select').selectOption('a1');
  await ready('a1');
  const teacher = await run('I am a teacher', 'end');
  assert.equal(teacher.proposals.state, 'unique');
  assert.equal(teacher.candidate_count, 1);
  assert.equal(await page.locator('#sx-interpretations').isVisible(), false);
  const lunch = await run('I am having lunch', 'end');
  assert.equal(lunch.proposals.valid_candidate_count, 5);
  const meal = await page.locator('#sx-candidate').evaluate(select =>
    [...select.options].find(option => option.textContent.includes('eat or drink')).value);
  await page.locator('#sx-candidate').selectOption(meal);
  const having = page.locator('#sx-sentence button').filter({hasText: /^having$/i});
  const credits = page.locator('#sx-word-credits');
  const object = credits.getByRole('button', {name: 'Placing a direct object after its verb', exact: true});
  const progressive = credits.getByRole('button', {name: 'Present continuous', exact: true});
  const highlighted = async () => (await page.locator('#sx-sentence mark').allTextContents()).filter(word => word.trim());
  await having.click();
  assert.match(await credits.innerText(), /eat or drink/);
  await progressive.click();
  assert.deepEqual(await highlighted(), ['I', 'am', 'having']);
  await object.click();
  assert.deepEqual(await highlighted(), ['having', 'lunch']);
  const rule = credits.getByRole('region', {name: 'Matched rule'});
  assert.equal(await rule.locator('code').isVisible(), true);
  assert.match(await rule.locator('code').innerText(), /verb: <ObjectTakingVerb>/);
  assert.ok((await rule.innerText()).includes('verb -[dobj]-> object; verb << object'));
  assert.ok((await rule.innerText()).includes('having —dobj→ lunch'));
  assert.ok((await rule.innerText()).includes('having precedes lunch'));
  const gerund = await run('Having lunch takes an hour', 'end');
  assert.equal(gerund.proposals.state, 'unresolved');
  await having.click();
  assert.match(await credits.innerText(), /Possible Concepts[\s\S]*eat or drink/);
  assert.equal(await progressive.count(), 0);
  await object.click();
  assert.deepEqual(await highlighted(), ['Having', 'lunch']);
  const early=await page.locator('#sx-checkpoint').evaluate(e=>[...e.options].find(option=>option.value.startsWith('{')).value);
  const untaught=await run('I am going to the park',early);
  assert.equal(untaught.preparation_checked,true);
  assert.equal(untaught.proposals.valid_candidate_count,0);
  assert.ok(untaught.proposals.match_diagnostics.some(d=>d.code==='not_taught'));
  assert.match(await page.locator('#sx-problems').innerText(),/hasn’t been introduced at this checkpoint/);
  await page.setViewportSize({width:375,height:900});
  await run('I am going to the store');
  assert.ok(await page.locator('#sentence-explorer').evaluate(e=>e.scrollWidth<=e.clientWidth));
  await page.screenshot({path:output+'/provider-membership-mobile.png'});
  assert.deepEqual(errors,[]);
  console.log(JSON.stringify({cumulativeLevels:6,knownUnassigned:true,unknownConcept:true,notTaught:true,enterSubmits:true,mobile:true,pageErrors:errors}));
  await browser.close();
})().catch(async error=>{console.error(error);await browser?.close();process.exitCode=1;});
