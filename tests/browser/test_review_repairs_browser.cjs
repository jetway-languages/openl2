/* Real English compiler snapshot. Navigation-only findings are injected in the
 * browser where no matching validation failure exists; course files stay intact. */
const {chromium} = require('playwright');
const assert = require('node:assert/strict');
const fs = require('node:fs');
let browser;
(async () => {
  const base = process.argv[2] || 'http://127.0.0.1:8895';
  const out = process.argv[3] || '/tmp/openl2-review-repairs-browser';
  fs.mkdirSync(out, {recursive:true});
  browser = await chromium.launch({headless:true, ...(process.env.CHROME_PATH ? {executablePath:process.env.CHROME_PATH} : {})});
  const page = await browser.newPage({viewport:{width:1440,height:1000}});
  const errors = [];
  page.on('pageerror', error => errors.push(error.message));
  await page.goto(base + '/?tab=overview&level=a2');
  await page.waitForFunction(() => typeof snapshot !== 'undefined' && snapshot?.validation_pending === false, null, {timeout:180000});
  const coverage = await page.evaluate(() => snapshot.linguistic_coverage.unchecked_text_count);
  assert.ok(coverage > 0, 'The English course has incomplete automatic language checks');
  const panel = page.locator('section.surface-card').filter({has:page.getByRole('heading', {name:'Linguistic coverage',exact:true})});
  assert.match(await panel.innerText(), new RegExp(coverage + ' text fields'));
  await panel.screenshot({path:out+'/coverage.png'});

  await page.getByRole('button', {name:'Concepts',exact:true}).click();
  const scopes = [];
  for (const scope of ['targets','available','backlog']) {
    await page.locator('#concept-scope').selectOption(scope);
    const group = await page.evaluate(scope => {
      const progress = snapshot.progress.levels.find(row => row.level === selectedLevel);
      const allowed = new Set(scope === 'targets' ? progress.scheduled_target_refs :
        scope === 'available' ? progress.available_target_refs : snapshot.progress.unscheduled_concept_refs);
      const set = snapshot.concept_sets.find(set => {
        const members = conceptSetConcepts(set);
        return members.some(c => allowed.has(c.ref)) && members.some(c => !allowed.has(c.ref));
      });
      if (!set) return null;
      return {name:set.name, key:conceptSetKey(set), ids:conceptSetConcepts(set).filter(c => allowed.has(c.ref)).map(c => c.id)};
    }, scope);
    assert.ok(group, 'A mixed-membership set exists for ' + scope);
    await page.locator('#search-input').fill(group.name);
    const card = page.locator('[data-card-key]').filter({has:page.getByRole('heading', {name:group.name,exact:true})}).first();
    assert.match(await card.locator('.card-meta').innerText(), new RegExp(group.ids.length + ' Concepts? in this view'));
    if (await card.locator('.card-right').innerText() === 'Expand') await card.locator('.card-summary').click();
    assert.deepEqual((await card.locator('.skill-concept-row').evaluateAll(nodes => nodes.map(n => n.dataset.conceptId))).sort(), group.ids.sort());
    const previewIds = await card.locator('.card-preview [data-concept-id]').evaluateAll(nodes => nodes.map(n => n.dataset.conceptId));
    assert.ok(previewIds.every(id => group.ids.includes(id)));
    await card.screenshot({path:out+'/concepts-'+scope+'.png'});
    scopes.push({scope,set:group.name,count:group.ids.length});
    await page.locator('#search-input').fill('');
  }
  await page.screenshot({path:out+'/scoped-concepts.png'});

  const navigation = [];
  for (const kind of ['listening','perform','reading','writing']) {
    const fixture = await page.evaluate(kind => {
      const lesson = snapshot.lessons.find(l => l.kind === kind && Object.keys(l.text_locations || {}).length);
      const entries = Object.entries(lesson.text_locations);
      // Deliberately choose nonfirst fields, including a learner turn and a reading answer.
      const pair = entries.find(([key]) => kind === 'reading' ? key.includes('reference_answer') :
        kind === 'perform' ? key.endsWith('.expect') : key.includes('.1.')) || entries[0];
      const [sourcePath, location] = pair;
      const issue = structuredClone(snapshot.issues.find(i => i.finding?.subject.text_location));
      issue.id = issue.finding.id = 'navigation-fixture-' + kind;
      issue.level = lesson.level;
      issue.finding.title = 'Navigation fixture: ' + kind;
      issue.finding.subject = {level:lesson.level,task_id:lesson.task_id,lesson_type:kind,
        lesson_name:location.lesson_name,exercise_id:'',concept_refs:[],text_location:location,source:''};
      issue.finding.actions = [{kind:'open_text',label:'Open example',concept_ref:null}];
      issue.finding.excerpt = lesson.preview.fields.find(field => field.source_path === sourcePath).text;
      issue.finding.breadcrumbs = [lesson.level,lesson.title];
      replaceSnapshot({...snapshot,issues:[issue]});
      primaryTab = 'issues'; issueLevel = lesson.level; searchText = ''; highlighted = '';
      navigate('replace');
      return {id:issue.id,key:textLocationKey(location),text:issue.finding.excerpt,sourcePath};
    }, kind);
    await page.locator('.issue-row[data-issue-id="'+fixture.id+'"]').click();
    await page.getByRole('button', {name:'Open example',exact:true}).click();
    await page.waitForFunction(key => document.activeElement?.dataset.textLocation === key, fixture.key);
    const target = page.locator('[data-text-location].highlight');
    assert.match(await target.getAttribute('class'), /exercise-review-field/);
    assert.ok((await target.innerText()).includes(fixture.text));
    await page.screenshot({path:out+'/open-'+kind+'.png'});
    await page.setViewportSize({width:375,height:900});
    await page.evaluate(() => {primaryTab = 'issues'; highlighted = ''; navigate('replace');});
    await page.locator('.issue-row[data-issue-id="'+fixture.id+'"]').click();
    await page.getByRole('button', {name:'Open example',exact:true}).click();
    await page.waitForFunction(key => document.activeElement?.dataset.textLocation === key, fixture.key);
    const bounds = await page.locator('[data-text-location].highlight').boundingBox();
    assert.ok(bounds.y >= 0 && bounds.y < 900, 'Exact field scrolled into the mobile viewport');
    assert.ok(await page.evaluate(() => document.documentElement.scrollWidth <= innerWidth));
    if (kind === 'reading') await page.screenshot({path:out+'/reading-mobile.png'});
    await page.setViewportSize({width:1440,height:1000});
    navigation.push({kind,field:fixture.sourcePath});
  }
  assert.deepEqual(errors, []);
  console.log(JSON.stringify({coverage,scopes,navigation,mobile:true,pageErrors:errors,screenshots:out}));
})().finally(async () => {await browser?.close();}).catch(error => {console.error(error);process.exitCode=1;});
