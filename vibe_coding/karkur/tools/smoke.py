import sys
from playwright.sync_api import sync_playwright
errors=[]
with sync_playwright() as pw:
    browser=pw.chromium.launch(executable_path='/usr/bin/google-chrome')
    for width in [int(a) for a in sys.argv[1:]] or [1366,390,320,820,1090]:
        page=browser.new_page(viewport={'width':width,'height':840},has_touch=width<550,reduced_motion='reduce')
        page.on('pageerror',lambda e:errors.append(str(e.stack)[:510]))
        page.on('response',lambda r: errors.append('status '+str(r.status)+' '+r.url[:60]) if r.status>=400 else None)
        page.set_default_timeout(6000)
        page.goto('http://127.0.0.1:8896/',timeout=30000)
        page.evaluate('document.fonts.ready')
        loc=lambda s:page.locator(s).first
        click=lambda s:loc(s).click()
        txt=lambda s:loc(s).inner_text()
        def layout(tag):
            page.wait_for_timeout(100)
            measures=page.evaluate("""() => [innerWidth,document.documentElement.scrollWidth,Array.from(document.querySelectorAll('.controls .outline, nav, .topline, .sheet-body, .controls')).filter(el=>el.clientWidth>1 && el.scrollWidth>el.clientWidth+2).map(el=>[el.className,el.clientWidth,el.scrollWidth]) ]""")
            if measures[0]!=measures[1] or measures[2]:print(width,tag,'overflow',measures,flush=True)
        print('testing',width,flush=True)
        layout('home')
        assert '4,932' in txt('#stats')
        assert '2 צלמים' in txt('#stats')
        assert page.locator('.tile').count()==40
        click('#hero-next');click('#hero-prev')
        click('[data-size="small"]');click('#load-more')
        assert page.locator('.tile').count()>=80
        click('[data-size="standard"]')
        click('.tile .save');click('#favorites')
        assert page.locator('.tile').count()==1
        click('[data-open]')
        loc('#viewer[open]').wait_for()
        click('[data-file]')
        assert 'Amos' in txt('.info-list')
        click('[data-dismiss]')
        click('[data-zoom]');assert loc('#photo.zoomed').is_visible()
        click('[data-zoom]');click('#viewer [data-geotag]')
        loc('#pin-map').click(position={'x':160,'y':135})
        click('#save-pin')
        assert 'המיקום שלי' in txt('#details')
        page.keyboard.press('Escape')
        loc('#viewer').wait_for(state='hidden')
        click('nav a[data-view="map"]')
        layout('map')
        click('[data-place="mine"]')
        assert page.locator('.tile').count()==1
        click('[data-open]');click('#viewer [data-geotag]');click('#forget-pin')
        click('[data-close]');loc('#viewer').wait_for(state='hidden')
        click('nav [data-view="map"]')
        click('.photo-marker')
        assert page.locator('.tile').count()>5
        click('[data-clear]');click('[data-place="gas"]')
        assert 'דור אלון' in txt('.map-heading')
        click('nav [data-view="timeline"]');layout('timeline')
        click('[data-year="2026"]');click('.day');layout('date')
        assert 'ינואר' in txt('#tools')
        click('[data-dates]');layout('range')
        loc('[name=from]').fill('2024-06-01');loc('[name=to]').fill('2024-06-30')
        click('#range .primary')
        click('[data-people]');click('[data-person="1"]')
        assert int(txt('.title span').replace(',',''))>200
        loc('#sort').select_option('old');click('[data-open]')
        click('[data-move="1"]')
        assert txt('#position').startswith('2 /')
        page.keyboard.press('ArrowLeft');assert txt('#position').startswith('3 /')
        click('[data-play]');click('[data-play]')
        click('[data-close]');loc('#viewer').wait_for(state='hidden')
        click('nav [data-view=people]');layout('people')
        assert page.locator('.person').count()==2
        assert 'אורי מוסנזון' not in txt('#result')
        click('nav [data-view="gallery"]');click('[data-people]')
        assert 'אורי מוסנזון' not in txt('#sheet')
        click('[data-person="unknown"]')
        assert page.locator('.tile').count()==6
        assert 'ללא קרדיט צילום' in txt('#tools')
        assert 'אורי מוסנזון' not in loc('#result').inner_html()
        click('[data-open]')
        assert 'ללא קרדיט צילום' in txt('#details')
        click('[data-file]')
        assert 'לא צוין' in txt('.info-list') and 'אורי מוסנזון' not in txt('.info-list')
        click('[data-dismiss]');click('[data-on-person]')
        loc('#viewer').wait_for(state='hidden')
        assert page.locator('.tile').count()==6
        page.goto('http://127.0.0.1:8896/#gallery?person=2')
        page.reload()
        assert page.locator('.tile').count()==6 and 'ללא קרדיט צילום' in txt('#tools')
        assert page.evaluate("!photos.some(p=>match(p,{q:'Ori Mosenzon'}))")
        click('#search');loc('#find input').fill('אורי מוסנזון');click('#find .primary')
        assert page.locator('.tile').count()==0
        click('#search');loc('#find input').fill('מגפון');click('#find .primary')
        assert page.locator('.tile').count()>0
        click('[data-clear]');click('#hero-open')
        original=page.url
        page.reload();loc('#viewer[open]').wait_for()
        assert original==page.url
        click('[data-close]');loc('#viewer').wait_for(state='hidden')
        print('passed',width,errors[:4],flush=True)
        page.close()
    browser.close()
assert not errors,errors[:8]
