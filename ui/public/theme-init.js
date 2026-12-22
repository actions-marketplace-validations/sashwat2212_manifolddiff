(function () {
  try {
    var saved = window.localStorage.getItem('manifolddiff-theme');
    if (saved === 'light' || saved === 'dark') {
      document.documentElement.setAttribute('data-theme', saved);
    }
  } catch (e) {}
})();
