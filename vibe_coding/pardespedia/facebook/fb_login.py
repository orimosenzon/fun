import json,sys,time
from playwright.sync_api import sync_playwright
c=json.load(open('/home/ori/fun/vibe_coding/pardespedia/facebook_credentials.json'))
import os; SS=os.path.dirname(os.path.abspath(__file__))+'/out/'; os.makedirs(SS,exist_ok=True)
with sync_playwright() as p:
    ctx=p.chromium.launch_persistent_context('/home/ori/.config/pardespedia/fb_profile',channel='chrome',headless=False,locale='he-IL',viewport={'width':1280,'height':900})
    pg=ctx.pages[0] if ctx.pages else ctx.new_page()
    pg.goto('https://www.facebook.com/',wait_until='domcontentloaded'); time.sleep(4)
    for sel in ['button:has-text("Allow all cookies")','button:has-text("אפשר את כל קובצי ה-Cookie")','button:has-text("Decline optional cookies")']:
        try: pg.click(sel,timeout=1500)
        except: pass
    if pg.locator('input[name="email"]').count():
        pg.fill('input[name="email"]',c['email']); time.sleep(.7)
        pg.fill('input[name="pass"]',c['password']); time.sleep(.7)
        pg.keyboard.press('Enter'); time.sleep(10)
    pg.screenshot(path=SS+'fb1.png'); print(pg.url)
    # leave window open for human checkpoint if needed
    if 'checkpoint' in pg.url or 'two_step' in pg.url or 'login' in pg.url:
        print('WAITING for human, 5 min'); 
        for i in range(60):
            time.sleep(5)
            if 'checkpoint' not in pg.url and 'login' not in pg.url and 'two_step' not in pg.url: break
        pg.screenshot(path=SS+'fb2.png'); print('after',pg.url)
    ctx.close()
