"""Exercise the integrated client in Chrome, optionally fully offline."""
from playwright.sync_api import sync_playwright
from http.server import SimpleHTTPRequestHandler,ThreadingHTTPServer
from pathlib import Path
import sys,threading
class QuietHandler(SimpleHTTPRequestHandler):
    def log_message(self,*args):pass
server=ThreadingHTTPServer(('127.0.0.1',0),QuietHandler)
threading.Thread(target=server.serve_forever,daemon=True).start()
with sync_playwright() as p:
    b=p.chromium.launch(channel='chrome',args=['--use-angle=vulkan','--enable-features=Vulkan','--ignore-gpu-blocklist','--enable-gpu'])
    page=b.new_page(viewport=dict(width=1366,height=768))
    page.set_default_timeout(12000)
    errors=[]
    def error(e):
        if not errors:print(str(e)[:1260],flush=True)
        errors.append(str(e)[:220])
    page.on('pageerror',error)
    page.on('console',lambda m:error(m.text) if m.type=='error' else None)
    params='?event=glacier&demo&seed=7' if 'course' in sys.argv else ''
    if 'plumes' in sys.argv:params='?event=lake&demo&seed=7&q=high&fixed'
    if 'offline' in sys.argv:
        page.context.set_offline(True)
        page.goto(Path('standalone.html').resolve().as_uri()+params)
    elif 'live' in sys.argv:page.goto('http://127.0.0.1:8791/?garage')
    else:page.goto(f'http://127.0.0.1:{server.server_port}/'+params)
    def shot(name):
        page.wait_for_timeout(520)
        page.screenshot(path='/tmp/aj-'+name+'.jpg',quality=94)
        print(name,page.evaluate('window.game && [game.ev.id,game.state,game.tick,game.bike.airspeed,dbg.mode,game.fps]'),flush=True)
    wait=page.wait_for_function
    key=page.keyboard.press
    click=page.click
    ev=page.evaluate
    wait("!!window.astrajet1||document.getElementById('err').textContent.length>1",timeout=50000)
    shot('launch' if params else 'start')
    assert not errors, errors[:2]
    if 'plumes' in sys.argv:
        wait("game.ev.id==='lake' && game.bike.airspeed>35",timeout=60000)
        for bike in ['astra','zero','fohn']:
            if bike!='astra':
                click('#fleet');click('#nextBike');click('#bikeOK')
            wait({'astra':'astrajet1.astra.visible','zero':'astrajet1.zero.visible',
                  'fohn':'!astrajet1.astra.visible && !astrajet1.zero.visible'}[bike])
            # Inspect the half-float scene before bloom turns invalid plume pixels into white halos.
            bad=ev('''async()=>{
                const {renderer,post:{main}}=dbg, w=main.width>>2,h=main.height>>1;
                if(!main.samples)throw Error("Expected multisampling");
                const pixels=new Uint16Array(w*h*4);
                let bad=0;
                for(let frame=0;frame<8;frame++){
                    await new Promise(requestAnimationFrame);
                    renderer.readRenderTargetPixels(main,(main.width-w)>>1,0,w,h,pixels);
                    if(!pixels.some(x=>x))throw Error("Empty HDR readback");
                    // An all-ones exponent in binary16 means infinity or NaN.
                    for(let i=0;i<pixels.length;i++)if((pixels[i]&0x7c00)===0x7c00)bad++;
                }
                return bad;
            }''')
            shot('lake-'+bike)
            assert not bad,(bike,bad)
    if 'live' in sys.argv:
        assert ev('document.getElementById("hangar").open')
        shot('stage')
        def turn(dx,dy=0):
            page.mouse.move(545,351)
            page.mouse.down();page.mouse.move(545+dx,351+dy,steps=5);page.mouse.up()
        turn(-144,0);shot('astraRear')
        turn(414,29);shot('astraFront')
        click('#bikeOK');wait('astrajet1.astra.visible')
        key('Enter');wait('game.tick>220')
        click('#fleet');wait('document.querySelector("#hangar").open')
        state=ev('[game.tick,...game.bike.p,...game.bike.q,...game.bike.v]')
        key('ArrowLeft');shot('switching')
        assert ev('[game.tick,...game.bike.p,...game.bike.q,...game.bike.v]')==state
        click('#bikeOK');wait('!astrajet1.astra.visible&&!astrajet1.zero.visible')
        page.reload();wait("!!window.astrajet1 && document.querySelector('#hangar').open",timeout=50000)
        assert ev("document.querySelector('#bikeName').textContent==='FÖHN 27'")
        click('#bikeExit')
        click('#hold');click('#pSettings');click('#bBike');click('#nextBike');click('#bikeOK')
        click('#done');click('#pResume');wait('astrajet1.astra.visible')
        key('t');click('#mx');shot('astraTrail')
        key('t');click('#alps')
        page.goto('http://127.0.0.1:8791/?garage=astra')
        wait("!!window.astrajet1 && document.querySelector('#hangar').open",timeout=50000)
        assert ev("document.querySelector('#bikeName').textContent==='ASTRA R'")
        click('#bikeOK');wait("astrajet1.astra.visible")
    if 'course' in sys.argv:
        wait("game.state==='finished'",timeout=85000)
        assert ev("game.cp===8 && game.crashes===0")
        wait("document.querySelector('#finish.on')")
        shot('finish')
        click('#fNext');wait("game.ev.id==='first' && !astrajet1.active")
    if 'survey' in sys.argv:
        key('Escape');shot('pause')
        click('#pResume');click('#routes');shot('menu')
        click('#launch');shot('race')
        key('t');click('#mx');shot('mx')
        key('t');click('#alps');click('#build');shot('editor')
        key('b');shot('custom')
    if 'flight' in sys.argv:
        page.keyboard.down('w')
        wait("game.bike.airspeed>50")
        shot('bridge')
        page.keyboard.up('w')
        key('1');page.wait_for_timeout(55)
        shot('stunt')
        assert ev('game.bike.figure===1')
        page.keyboard.down('ArrowRight')
        wait('astrajet1.f.bank>.6')
        page.keyboard.up('ArrowRight')
        key('q');wait('game.acro');shot('acro')
        key('q');key('r')
        key('Tab');shot('map')
        click('#locations button:nth-child(3)')
        assert ev("astrajet1.f.start===2")
        key('c');shot('helmet')
        key('c');key('r')
        page.keyboard.down('x');wait("game.bike.v[1]<-8")
        wait("game.state==='crashed'");page.keyboard.up('x')
        assert ev("game.bike.crash==='water'")
        shot('splash')
        click('#again')
        key('v')
        wait("astrajet1.fx.tracking")
        key('c');wait("!astrajet1.fx.tracking")
        key('r');key('Enter')
        wait('dbg.rec.duration>2.3')
        key('Escape');click('#pReplay')
        wait("dbg.mode==='replay'")
        shot('replay')
        key('Escape')
        wait("dbg.mode==='play'")
        assert ev("astrajet1.paused")
        click('#pResume')
    if 'hangar' in sys.argv:
        assert ev('astrajet1.astra.visible')
        click('#fleet');shot('garage')
        page.mouse.move(610,342);page.mouse.down();page.mouse.move(675,342,steps=6);page.mouse.up()
        click('#bikeZoom');shot('zoom')
        click('#bikeReset');click('#nextBike');shot('zero')
        key('ArrowRight');shot('fohnbay')
        key('Enter');wait("!astrajet1.zero.visible && !astrajet1.astra.visible")
        key('j');click('#prevBike');key('Escape');wait('!document.querySelector("#hangar").open')
        assert ev('!astrajet1.zero.visible && !astrajet1.astra.visible')
        click('#routes');shot('menu');click('#menuFleet');click('#nextBike')
        click('#bikeOK');click('#alps');wait('astrajet1.astra.visible');shot('newbike')
        page.set_viewport_size(dict(width=390,height=844))
        click('#fleet');shot('phonebay')
        click('#bikeOK');shot('phonefly')
        click('#routes');shot('phoneMenu')
        click('#alps');page.set_viewport_size(dict(width=1366,height=768))
    if 'models' in sys.argv:
        def switch(index):
            click('#hold');click('#pBike');click(f'#bikeCards button:nth-child({index})')
            click('#bikeOK');click('#pResume')
        switch(3)
        wait('!astrajet1.zero.visible && !astrajet1.astra.visible')
        shot('other')
        key('t');click('#mx');shot('classic')
        switch(2);wait('astrajet1.zero.visible')
        shot('mx')
        page.keyboard.down('w');wait('game.bike.airspeed>29');page.keyboard.up('w')
        shot('trail')
        key('c');shot('trailcam')
        key('t');click('#alps')
    if 'extras' in sys.argv:
        click('#routes');click('#bLang')
        assert ev("document.documentElement.lang==='en'")
        click('#bHelp');click('#hClose')
        click('#bStory');click('#story .gp')
        shot('story');click('#story .skip')
        click('#bLang');click('#free')
        wait("game.ev.id==='free' && !astrajet1.active")
        shot('foehn')
        key('t');click('#alps')
    if 'film' in sys.argv:
        key('r');key('Enter')
        wait('dbg.rec.duration>2.6')
        key('Escape');click('#pReplay');wait("dbg.mode==='replay'")
        with page.expect_download(timeout=50000) as download:
            click('#rSave')
        movie=download.value
        print(movie.suggested_filename,movie.path().stat().st_size,flush=True)
        assert movie.path().stat().st_size>20000
        movie.save_as('/tmp/aj-film.'+movie.suggested_filename.split('.')[-1])
    if 'climate' in sys.argv:
        def change(name,*controls):
            key('Escape');click('#pSettings')
            for item in controls:click('#'+item)
            click('#done');click('#pResume');shot(name)
        change('golden','bTime','bTime')
        change('dusk','bTime')
        change('rain','bTime','bWx')
        change('snow','bWx')
        change('noon','bTime','bWx')
        assert ev('astrajet1.land.u.climate.value.length()===0')
    if 'phone' in sys.argv:
        page.set_viewport_size(dict(width=390,height=844))
        shot('mobile')
        click('#routes');shot('mobilemenu')
        click('#alps')
        box=page.locator('#stick').bounding_box()
        page.mouse.move(box['x']+45,box['y']+46);page.mouse.down()
        page.mouse.move(box['x']+49,box['y']+98)
        wait("game.bike.v[1]>2")
        page.mouse.up()
        click('#hold');shot('mobilepause')
        click('#pSettings');shot('mobilesettings');click('#done')
        click('#pResume');click('#build');shot('mobileeditor')
        click('#flyWorld');page.set_viewport_size(dict(width=1366,height=768))
    if 'editor' in sys.argv:
        page.set_viewport_size({'width':1366,'height':768})
        page.evaluate('astrajet1.reset(0)')
        page.set_default_timeout(15000)
        page.keyboard.press('b')
        wait("astrajet1.editor.active")
        page.mouse.move(524,384)
        shot('editor')
        page.mouse.click(524,384)
        assert page.evaluate('astrajet1.editor.world.doc.strokes.length===1')
        page.keyboard.press('Control+z')
        assert page.evaluate('astrajet1.editor.world.doc.strokes.length===0')
        page.click('#library')
        page.click('#saveCopy')
        shot('library')
        page.click('[data-new="meadow"]')
        assert page.evaluate('astrajet1.land.custom&&astrajet1.land.trees.length===0')
        page.fill('#worldName','חוף השמש')
        page.mouse.click(524,384)
        assert page.evaluate('astrajet1.land.ground(0,0)>70')
        page.click('#undo')
        assert page.evaluate('astrajet1.land.ground(0,0)===24')
        page.click('#redo')
        assert page.evaluate('astrajet1.land.ground(0,0)>70')
        page.click('[data-tool="water"]')
        page.mouse.move(265,490)
        page.mouse.down()
        page.mouse.move(765,475,steps=12)
        page.mouse.up()
        assert page.evaluate('''()=>{const [x,z]=astrajet1.editor.world.doc.strokes.at(-1).points[0];return astrajet1.land.ground(x,z)<0}''')
        page.click('#categories button:nth-child(2)')
        page.click('[data-tool="mixed"]')
        page.mouse.move(350,330)
        page.mouse.down()
        page.mouse.move(673,330,steps=12)
        page.mouse.up()
        assert page.evaluate('astrajet1.land.trees.length>0')
        page.click('#categories button:nth-child(3)')
        page.click('[data-tool="chapel"]')
        page.mouse.click(740,350)
        page.click('[data-tool="chalet"]')
        page.mouse.click(705,335)
        page.mouse.click(761,315)
        assert page.evaluate('astrajet1.land.village.plots.length===3')
        page.click('[data-tool="pick"]')
        page.mouse.click(761,315)
        page.select_option('#properties select','4')
        page.mouse.click(822,283)
        assert page.evaluate('astrajet1.land.village.plots.length===3 && astrajet1.land.village.plots.at(-1)[5]===4')
        page.click('[data-tool="spawn"]')
        page.mouse.click(520,580)
        shot('built')
        page.click('#saveWorld')
        page.click('#library')
        with page.expect_download() as download:
            page.click('#exportWorld')
        saved=download.value
        assert saved.suggested_filename.endswith('.json')
        page.click('[data-new="islands"]')
        page.wait_for_function("astrajet1.editor.world.doc.base==='islands'")
        shot('islands')
        page.click('#saveWorld')
        page.click('#library')
        assert page.locator('#worldList>div').count()==3
        page.locator('#worldList>div').filter(has_text='חוף השמש').locator('button').first.click()
        assert page.evaluate('astrajet1.land.village.plots.length===3')
        page.click('#library')
        page.locator('#fileWorld').set_input_files(saved.path())
        page.wait_for_function("!document.getElementById('worldLibrary').open")
        page.click('#flyWorld')
        assert page.evaluate("astrajet1.standby && astrajet1.f.start===-1")
        assert page.evaluate('''()=>{const f=astrajet1.f;const [x,z]=astrajet1.land.village.plots[0];return f.obstacle(x,astrajet1.land.ground(x,z)+2,z)==='house'}''')
        shot('testflight')
        click('#routes');click('#launch')
        wait("game.ev.id==='glacier' && !astrajet1.land.custom")
        key('t');click('#alps')
        wait("astrajet1.land.custom && astrajet1.land.village.plots.length===3")
        assert ev('astrajet1.f.start===-1')
        if 'history' in sys.argv:
            key('Enter');wait("dbg.rec.duration>10.1",timeout=25000)
            click('#routes');wait("async ()=>(await dbg.flights.list()).length>0")
            click('#bHist');click('#hlist [data-a="w"]')
            wait("dbg.mode==='replay' && astrajet1.land.custom")
            assert ev("astrajet1.land.village.plots.length===3")
            shot('saved')
            key('Escape');click('#hiClose');click('#alps')
            wait("astrajet1.f.start===-1 && astrajet1.land.custom")
    assert not errors,errors[:2]
    b.close()
