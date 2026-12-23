const CACHE="metro-sarathi-shell-v10";
const SHELL=["/","/assets/style.css","/assets/app.js","/assets/manifest.webmanifest",
             "/assets/icon-192.png","/assets/icon-512.png","/assets/namma_metro_map.jpg"];
self.addEventListener("install",event=>{
  event.waitUntil(caches.open(CACHE).then(cache=>cache.addAll(SHELL)).then(()=>self.skipWaiting()));
});
self.addEventListener("activate",event=>{
  event.waitUntil(
    caches.keys().then(keys=>Promise.all(keys.filter(k=>k!==CACHE).map(k=>caches.delete(k)))).then(()=>self.clients.claim())
  );
});
self.addEventListener("fetch",event=>{
  const url=new URL(event.request.url);
  if(event.request.method!=="GET" || url.origin!==self.location.origin || url.pathname.startsWith("/api/"))return;
  if(event.request.mode==="navigate"){
    event.respondWith(fetch(event.request).catch(()=>caches.match("/")));
  }else if(url.pathname.startsWith("/assets/")){
    event.respondWith(fetch(event.request).catch(()=>caches.match(event.request)));
  }
});
