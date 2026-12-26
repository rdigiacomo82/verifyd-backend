"""Public organization names only. Never transmit applicant or account data."""
import asyncio
import json
import logging
import re
import urllib.request
from database import get_db

SOURCES = {
    "SEC": "https://www.sec.gov/files/company_tickers.json",
    "FDIC": "https://api.fdic.gov/banks/institutions?filters=ACTIVE%3A1&fields=NAME&limit=10000&format=json",
}
# Short or ambiguous brands can be reserved explicitly by reviewers.
EXTRA = """
att atandt verizonbusiness verizonfios fios optimum spectrum chartercommunications
boostmobile cricketwireless mintmobile tracfone uscellular xfinity comcast
googlecloud googleplay googlepay android alphabet amazonprime amazonpay primevideo
microsoft365 azure xbox office365 outlook onedrive applemusic applepay icloud iphone
metapay messenger threads snapchat pinterest reddit discord twitch signalapp
telegram tiktokshop roblox minecraft epicgames fortnite playstation nintendo
spotify hulu paramount paramountplus disneyplus espn ticketmaster stubhub
warnerbros cnn foxnews nytimes washingtonpost usatoday bbcnews associatedpress
stripe square blockinc revolut chime coinbase binance robinhood discover
jpmorganchase capitalone bankofny bnymellon bankofamerica chasebank americanexpress
amex usbank tdbank citizensbank santander hsbc goldmansachs morganstanley
schwab charlesschwab fidelity vanguard navyfederal usaa experian equifax transunion
geico statefarm allstate progressive libertyMutual aflac metlife prudential
deltaairlines unitedairlines southwestairlines americanairlines jetblue spiritairlines
britishairways emirates marriott hilton hyatt expedia bookingcom lyft doordash
grubhub ubereats instacart etsy ebay shopify wayfair bestbuy homedepot lowes
samsclub bjswholesale macys nordstrom sephora walmartplus walgreens cvshealth
cvs riteaid wholefoods traderjoes wegmans publix kroger aldi mcdonalds burgerking
wendys tacobell starbucks dunkin chickfila dominos pizzahut subwayrestaurants
cocacola pepsico redbull nestle cargill marsinc kochindustries bechtel
patagonia newbalance underarmour lululemon reebok gucci chanel louisvuitton
rolex toyota lexus ford fordMotorCompany gmchevrolet generalmotors chevrolet
honda nissan hyundai kia bmw mercedesbenz volkswagen audi rivian porsche
boeing airbus exxonmobil chevron shellenergy nationalgrid conedison pseg
dell lenovo huawei sony panasonic qualcomm nvidia amd broadcom intuit turbotax
quickbooks salesforce servicenow workday snowflake databricks anthropic claudeai
perplexityai github gitlab dropbox docusign zoom zoomvideo slack canva figma
cloudflare godaddy hostinger wordpress wix squarespace norton mcafee crowdstrike
okta lastpass bitwarden dashlane paypalcredit venmosupport cashapps supportapple
usdepartmentofeducation deptofeducation usdeptofstate statedepartment usstateDept
departmentofjustice usdoj doj uscis cbp tsa uscustoms borderpatrol secretservice
usarmy usnavy usairforce usmarines uscg dod pentagon veteransaffairs medicare
medicaid healthcaregov hhs ssaGov irsgov ustreasury federalreserve fdic finra
cfpb secgov ftcgov uspto epa noaa nps dol usdol usdot ntsb faa amtrak
uscourts supremecourt congress ussenate ushouse usaGov uspostoffice uspsoig
nygov nyc nycschools nycdeptofeducation nyceducation schoolsnycgov nycdot nycdob
nycsca nycdep nycha nychealth nysed nysdmv nysdol nysp nyc311 mtainfo lirr
metroNorth njtransit lapd lausd cpsedu dadeschools houstonisd fairfaxschools
chicagopublicschools bostonpublicschools greatschools powerschool schoology clever
googleclassroom classdojo canvaslms blackboard khanacademy coursera collegeboard
pearson scholastic yale princeton columbiauniversity cornell dartmouth upenn
brownuniversity caltech dukeuniversity ucla ucberkeley usc universityofchicago
cuny suny stonybrook hofstra rutgers georgetown johnshopkins oxforduniversity
cambridgeuniversity harvarduniversity stanforduniversity mitmed
clevelandclinic northwell northwellhealth mountsinai nyulangone nyphospital
newyorkpresbyterian massgeneral bostonchildrens stjude unitedhealthcare optum
aetna cigna bluecross blueshield anthem kaiserpermanente humana goodrx
pfizer moderna merck johnsonandjohnson jnj eliLilly novonordisk abbott roche
americanredcross salvationarmy ymca unitedway feedingamerica habitatforhumanity
doctorswithoutborders worldhealthorganization whoint unesco worldbank imf
americanheartassociation americancancersociety aclu aspca makeawish goodwill
verifyd vfvid verifydcircle verifydsafety verifydvideo verifydtherapy verifyddocs
verifydclassroom verifydhandle
""".lower().split()

def aliases(title):
    title = re.sub(r'\s+/[A-Z]{2,4}/?$', '', title.strip().upper())
    for label in (title, re.sub(r'(?:[ ,.]+(?:CORPORATION|CORP|INCORPORATED|INC|PLC|LTD|LIMITED|LLC|CO|COMPANY|NATIONAL ASSOCIATION|N\.A|NA)\.?)+$', '', title)):
        if not label.isascii():
            continue
        key = re.sub('[^a-z0-9]', '', label.lower())
        if 5 <= len(key) <= 24 and re.match('[a-z]',key) and key not in {'company','group','holdings','financial','international','national','first','trust','bancorp','limited'}:
            yield key

def fetch(source):
    req=urllib.request.Request(SOURCES[source],headers={'User-Agent':'VeriFYD Registry support@vfvid.com','Accept':'application/json'})
    with urllib.request.urlopen(req, timeout=20) as response:
        payload=json.loads(response.read(16000000))
    titles=([row['title'] for row in payload.values()] if source=='SEC' else
            [row['data']['NAME'] for row in payload['data']])
    names={name for title in titles for name in aliases(title)}
    if not 1000 <= len(names) <= 50000:
        raise ValueError('Unexpected directory size')
    return sorted(names)

def refresh(source):
    with get_db() as conn:
        cur=conn.cursor()
        cur.execute("""INSERT INTO vf_org_updates(source,attempt) VALUES (%s,now())
          ON CONFLICT(source) DO UPDATE SET attempt=now() WHERE
          vf_org_updates.attempt<now()-interval '6 hours' AND
          (vf_org_updates.updated IS NULL OR vf_org_updates.updated<now()-interval '7 days')
          RETURNING source""",(source,))
        if not cur.fetchone():
            return
    names=fetch(source)
    with get_db() as conn:
        cur=conn.cursor()
        cur.execute("INSERT INTO vf_org_names SELECT unnest(%s::text[]) ON CONFLICT DO NOTHING",(names,))
        added=cur.rowcount
        cur.execute("UPDATE vf_org_updates SET updated=now(),entries=%s WHERE source=%s",(len(names),source))
    logging.getLogger('uvicorn.error').info('Organization registry %s checked %d names, added %d',source,len(names),added)

async def synchronize():
    while True:
        for source in SOURCES:
            try:
                await asyncio.to_thread(refresh,source)
            except Exception as exc:
                logging.getLogger('uvicorn.error').warning('Organization registry %s refresh failed (%s)',source,type(exc).__name__)
        await asyncio.sleep(21600)
