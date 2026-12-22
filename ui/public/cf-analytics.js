(function () {
  try {
    var meta = document.querySelector('meta[name="cf-beacon-token"]');
    var token = meta ? (meta.getAttribute('content') || '').trim() : '';
    if (token && token.indexOf('VITE_CF_BEACON_TOKEN') === -1) {
      var s = document.createElement('script');
      s.defer = true;
      s.src = 'https://static.cloudflareinsights.com/beacon.min.js';
      s.setAttribute('data-cf-beacon', JSON.stringify({ token: token, spa: true }));
      document.head.appendChild(s);
    }
  } catch (e) {}
})();
